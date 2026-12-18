from datetime import datetime, timedelta, timezone

import pandas as pd
import pytest
from sqlalchemy import select

from src.database import PaperPositionRecord, PaperTradeRecord, make_session_factory
from src.engine.costs import DP_CHARGE, india_delivery_fees, intraday_fees, net_return
from src.engine.paper_broker import PaperBroker

T0 = datetime(2026, 9, 21, 4, 0, tzinfo=timezone.utc)  # 09:30 IST, a Monday


class FakeFeed:
    def __init__(self, prices=None):
        self.prices = dict(prices or {})
        self.bars = {}

    def last_price(self, symbol):
        if symbol not in self.prices:
            raise ValueError(f"{symbol}: no price")
        return self.prices[symbol]

    def bars_since(self, symbol, since):
        df = self.bars.get(symbol)
        if df is None:
            return pd.DataFrame()
        return df[df.index > pd.Timestamp(since)]


class FakeClock:
    def __init__(self):
        self.open, self.day = True, "2026-09-21"

    def is_open(self, now=None):
        return self.open

    def today_ist(self, now=None):
        return self.day


def no_fees(side, value):
    return 0.0


def bar(minutes_after_t0, o, h, l, c):
    return pd.DataFrame(
        {"Open": [o], "High": [h], "Low": [l], "Close": [c]}, index=pd.DatetimeIndex([T0 + timedelta(minutes=minutes_after_t0)])
    )


def make(tmp_path, fees=no_fees, slippage=0.0, cash=1_000_000.0, prices=None, name="p.db"):
    now = [T0]
    feed, clock = FakeFeed(prices or {"AAA": 100.0}), FakeClock()
    sessions = make_session_factory(f"sqlite:///{tmp_path / name}")
    broker = PaperBroker(sessions, feed, clock, initial_cash=cash, fees=fees, slippage=slippage, now_fn=lambda: now[0])
    return broker, feed, clock, now, sessions


def test_buy_creates_position_with_bracket_levels_from_signal_price(tmp_path):
    broker, feed, _, _, sessions = make(tmp_path)
    fill = broker.buy_with_bracket("AAA", 100, 102.0, 0.02, 0.05)  # signal price 102, market 100
    assert fill.status == "filled" and fill.broker_order_id.startswith("paper-")
    with sessions() as s:
        pos = s.get(PaperPositionRecord, "AAA")
        assert (pos.qty, pos.avg_price, pos.stop, pos.target) == (100, 100.0, 99.96, 107.1)
    pf = broker.portfolio()
    assert (
        pf.cash == 990_000.0
        and pf.equity == 1_000_000.0
        and pf.positions == {"AAA": 10_000.0}
        and pf.position_qty == {"AAA": 100}
    )


def test_open_position_counts_as_open_bracket_order_and_blocks_second_buy(tmp_path):
    broker, *_ = make(tmp_path)
    assert broker.has_open_order("AAA") is False
    broker.buy_with_bracket("AAA", 10, 100.0, 0.02, 0.05)
    assert broker.has_open_order("AAA") is True
    with pytest.raises(ValueError, match="already open"):
        broker.buy_with_bracket("AAA", 10, 100.0, 0.02, 0.05)


def test_insufficient_cash_is_rejected_without_side_effects(tmp_path):
    broker, _, _, _, sessions = make(tmp_path, cash=5_000.0)
    with pytest.raises(ValueError, match="insufficient cash"):
        broker.buy_with_bracket("AAA", 100, 100.0, 0.02, 0.05)
    assert broker.portfolio().cash == 5_000.0 and broker.has_open_order("AAA") is False


def test_slippage_is_adverse_on_both_sides(tmp_path):
    broker, feed, _, _, sessions = make(tmp_path, slippage=0.005)
    broker.buy_with_bracket("AAA", 100, 100.0, 0.02, 0.05)
    with sessions() as s:
        assert s.get(PaperPositionRecord, "AAA").avg_price == pytest.approx(100.5)
    broker.sell("AAA", 100)
    with sessions() as s:
        assert s.scalar(select(PaperTradeRecord.exit_price)) == pytest.approx(99.5)


@pytest.mark.parametrize("value, buy, sell", [(2_200, 10.4003, 10.0703), (10_000, 47.274, 45.774)])
def test_delivery_fees_equal_angel_ones_calculator_plus_the_dp_charge_on_a_sale(value, buy, sell):
    """The amounts Angel One's calculator returned on 2026-11-11 for this account (0.3% brokerage); it leaves the DP charge out."""
    assert india_delivery_fees("BUY", value) == pytest.approx(buy, abs=0.001)
    assert india_delivery_fees("SELL", value) == pytest.approx(sell + DP_CHARGE, abs=0.001)
    assert DP_CHARGE == pytest.approx(20 * 1.18)


def test_a_small_delivery_round_trip_is_dear():
    def round_trip(value):
        return (india_delivery_fees("BUY", value) + india_delivery_fees("SELL", value)) / value

    assert round_trip(2_200) == pytest.approx(0.0200, abs=0.0002)  # the DP charge alone is 1.07% of Rs 2,200
    assert round_trip(10_000) == pytest.approx(0.0117, abs=0.0002)


def test_net_return_costs_a_trade_from_its_fills_at_the_schedule_given():
    """What the forward report uses, so a trade booked at an old schedule is judged at today's."""
    flat = net_return(100.0, 100.0, 50, intraday_fees)  # Rs 5,000 in and out at the same price: the fees alone
    assert flat == pytest.approx(-0.00106, abs=0.00001)
    assert net_return(100.0, 101.0, 50, intraday_fees) == pytest.approx(0.01 + flat, abs=0.00002)
    assert net_return(100.0, 100.0, 22, india_delivery_fees) == pytest.approx(-0.0200, abs=0.0002)  # Rs 2,200 delivery
    assert net_return(100.0, 101.0, 50, lambda side, value: 0.0) == pytest.approx(0.01)


def test_sell_records_trade_with_fees_and_updates_cash(tmp_path):
    broker, feed, _, _, sessions = make(tmp_path, fees=india_delivery_fees)
    broker.buy_with_bracket("AAA", 100, 100.0, 0.02, 0.05)
    feed.prices["AAA"] = 110.0
    broker.sell("AAA", 100)
    with sessions() as s:
        [trade] = s.scalars(select(PaperTradeRecord)).all()
        assert s.get(PaperPositionRecord, "AAA") is None
    gross = 1_000.0
    assert trade.reason == "SIGNAL" and trade.net_pnl == pytest.approx(gross - trade.fees)
    assert 115 < trade.fees < 125  # 0.93% of about Rs 10,500 traded each way, plus the Rs 23.60 DP charge
    assert broker.portfolio().cash == pytest.approx(1_000_000.0 + trade.net_pnl)


def test_partial_sell_reduces_quantity_and_oversell_is_rejected(tmp_path):
    broker, _, _, _, sessions = make(tmp_path)
    broker.buy_with_bracket("AAA", 100, 100.0, 0.02, 0.05)
    broker.sell("AAA", 40)
    with sessions() as s:
        assert s.get(PaperPositionRecord, "AAA").qty == 60
    with pytest.raises(ValueError, match="cannot sell"):
        broker.sell("AAA", 61)
    with pytest.raises(ValueError, match="cannot sell"):
        broker.sell("NOPE", 1)


def stop_target_case(tmp_path, bars):
    broker, feed, _, now, sessions = make(tmp_path)
    broker.buy_with_bracket("AAA", 100, 100.0, 0.02, 0.05)  # stop 98.00, target 105.00
    feed.bars["AAA"] = bars
    now[0] = T0 + timedelta(hours=1)
    pf = broker.portfolio()
    with sessions() as s:
        trades = s.scalars(select(PaperTradeRecord)).all()
    return pf, trades


def test_stop_hit_intraday_exits_at_stop_price(tmp_path):
    pf, [t] = stop_target_case(tmp_path, bar(10, 100, 101, 97.0, 98.5))
    assert t.reason == "STOP" and t.exit_price == 98.0 and pf.positions == {} and pf.cash == pytest.approx(999_800.0)


def test_target_hit_exits_at_target_price(tmp_path):
    pf, [t] = stop_target_case(tmp_path, bar(10, 101, 106.0, 100.5, 105.5))
    assert t.reason == "TARGET" and t.exit_price == 105.0 and pf.cash == pytest.approx(1_000_500.0)


def test_gap_below_stop_exits_at_the_open_not_the_stop(tmp_path):
    _, [t] = stop_target_case(tmp_path, bar(10, 95.0, 96.0, 94.0, 95.5))
    assert t.reason == "STOP" and t.exit_price == 95.0


def test_gap_above_target_exits_at_the_open(tmp_path):
    _, [t] = stop_target_case(tmp_path, bar(10, 108.0, 109.0, 107.0, 108.5))
    assert t.reason == "TARGET" and t.exit_price == 108.0


def test_stop_wins_when_one_bar_touches_both_levels(tmp_path):
    _, [t] = stop_target_case(tmp_path, bar(10, 100.0, 106.0, 97.0, 101.0))
    assert t.reason == "STOP"


def test_no_exit_when_price_stays_between_levels(tmp_path):
    pf, trades = stop_target_case(tmp_path, bar(10, 100.0, 104.0, 99.0, 101.0))
    assert trades == [] and pf.position_qty == {"AAA": 100}


def test_bars_are_not_rechecked_after_being_processed(tmp_path):
    broker, feed, _, now, sessions = make(tmp_path)
    broker.buy_with_bracket("AAA", 100, 100.0, 0.02, 0.05)
    feed.bars["AAA"] = bar(10, 100.0, 104.0, 99.0, 101.0)
    now[0] = T0 + timedelta(hours=1)
    broker.portfolio()
    with sessions() as s:  # checked through the last FINISHED bar (its start time), so nothing at or before it is replayed again
        assert s.get(PaperPositionRecord, "AAA").last_checked.replace(tzinfo=timezone.utc) == T0 + timedelta(minutes=10)


def test_bars_before_entry_cannot_trigger_a_stop(tmp_path):
    broker, feed, _, now, sessions = make(tmp_path)
    feed.bars["AAA"] = bar(-30, 90.0, 91.0, 89.0, 90.0)  # a crash BEFORE we bought
    broker.buy_with_bracket("AAA", 100, 100.0, 0.02, 0.05)
    now[0] = T0 + timedelta(hours=1)
    assert broker.portfolio().position_qty == {"AAA": 100}


def test_price_feed_failure_values_position_at_cost_and_does_not_crash(tmp_path):
    broker, feed, *_ = make(tmp_path)
    broker.buy_with_bracket("AAA", 100, 100.0, 0.02, 0.05)
    del feed.prices["AAA"]
    assert broker.portfolio().equity == pytest.approx(1_000_000.0)


def test_start_of_day_equity_is_the_previous_days_last_mark(tmp_path):
    broker, feed, clock, now, _ = make(tmp_path)
    broker.buy_with_bracket("AAA", 100, 100.0, 0.02, 0.05)
    feed.prices["AAA"] = 104.0
    day1 = broker.portfolio()  # first call ever: no previous mark yet
    assert day1.start_of_day_equity == pytest.approx(1_000_400.0)
    clock.day = "2026-09-22"
    feed.prices["AAA"] = 101.0
    day2 = broker.portfolio()
    assert day2.start_of_day_equity == pytest.approx(1_000_400.0) and day2.equity == pytest.approx(1_000_100.0)


def test_market_open_delegates_to_the_clock(tmp_path):
    broker, _, clock, _, _ = make(tmp_path)
    assert broker.is_market_open() is True
    clock.open = False
    assert broker.is_market_open() is False


def test_state_persists_across_restarts_and_initial_cash_is_not_reset(tmp_path):
    broker, feed, clock, now, sessions = make(tmp_path, cash=500_000.0)
    broker.buy_with_bracket("AAA", 10, 100.0, 0.02, 0.05)
    reopened = PaperBroker(sessions, feed, clock, initial_cash=9_999_999.0, fees=no_fees, now_fn=lambda: now[0])
    pf = reopened.portfolio()
    assert pf.cash == 499_000.0 and pf.position_qty == {"AAA": 10}


def test_summary_reports_trades_win_rate_fees_and_exits(tmp_path):
    broker, feed, _, _, _ = make(tmp_path, fees=india_delivery_fees, prices={"AAA": 100.0, "BBB": 200.0})
    broker.buy_with_bracket("AAA", 100, 100.0, 0.02, 0.05)
    feed.prices["AAA"] = 110.0
    broker.sell("AAA", 100)  # winner
    broker.buy_with_bracket("BBB", 50, 200.0, 0.02, 0.05)
    feed.prices["BBB"] = 190.0
    broker.sell("BBB", 50)  # loser
    s = broker.summary()
    assert s["closed_trades"] == 2 and s["win_rate"] == 0.5 and s["open_positions"] == 0
    assert s["exits"] == {"STOP": 0, "TARGET": 0, "SIGNAL": 2} and s["fees_paid"] > 0
    assert s["equity"] == pytest.approx(1_000_000.0 + s["realized_net_pnl"])
    assert s["return_pct"] == pytest.approx(s["equity"] / 1_000_000.0 - 1)


def test_summary_with_no_trades(tmp_path):
    broker, *_ = make(tmp_path)
    s = broker.summary()
    assert s["closed_trades"] == 0 and s["win_rate"] is None and s["return_pct"] == 0.0


def test_works_end_to_end_inside_the_trading_pipeline(tmp_path):
    from src.config import RiskLimits, Settings
    from src.data.indicators import Snapshot
    from src.llm import AgentSignal
    from src.pipeline import TradingPipeline
    from tests.test_llm_and_pipeline import StubAgent

    broker, feed, _, _, sessions = make(tmp_path, prices={"AAA": 100.0})
    pipe = TradingPipeline(
        Settings(watchlist=("AAA",), dry_run=False, risk=RiskLimits()),
        [StubAgent(lambda s: AgentSignal(action="BUY", confidence=0.9, reasoning="t"))],
        broker,
        sessions,
        lambda sym: Snapshot(sym, 100.0, 98.0, 95.0, 60.0, 1000),
    )
    [r] = pipe.run_once()
    assert r.order_status == "filled" and broker.portfolio().position_qty == {"AAA": 500}  # 5% of 1,000,000 / 100
    [again] = pipe.run_once()  # already held: the risk engine refuses a second buy (no top-ups) before the broker is asked
    assert again.order_status is None and "already held" in again.risk.reason


def test_holdings_show_buy_date_live_price_and_profit_or_loss_best_first(tmp_path):
    broker, feed, _, _, _ = make(tmp_path, prices={"UP": 100.0, "DOWN": 200.0})
    broker.buy_with_bracket("UP", 10, 100.0, 0.08, 1.0)
    broker.buy_with_bracket("DOWN", 5, 200.0, 0.08, 1.0)
    feed.prices.update({"UP": 110.0, "DOWN": 180.0})
    up, down = broker.holdings()
    assert (up["symbol"], up["pnl"], round(up["pnl_pct"], 2), up["opened_at"]) == ("UP", 100.0, 0.10, T0)
    assert (down["symbol"], down["pnl"], round(down["pnl_pct"], 2), down["stop"]) == ("DOWN", -100.0, -0.10, 184.0)


def test_trade_history_lists_closed_trades_newest_first_with_both_dates(tmp_path):
    broker, feed, _, now, _ = make(tmp_path, prices={"AAA": 100.0, "BBB": 50.0})
    broker.buy_with_bracket("AAA", 10, 100.0, 0.08, 1.0)
    broker.buy_with_bracket("BBB", 10, 50.0, 0.08, 1.0)
    feed.prices.update({"AAA": 120.0, "BBB": 40.0})
    broker.sell("AAA", 10)
    now[0] = T0 + timedelta(days=1)
    broker.sell("BBB", 10)
    first, second = broker.trade_history()
    assert (first["symbol"], first["net_pnl"], first["opened_at"], first["closed_at"]) == (
        "BBB",
        -100.0,
        T0,
        T0 + timedelta(days=1),
    )
    assert (second["symbol"], second["net_pnl"], second["reason"]) == ("AAA", 200.0, "SIGNAL")


# ---------------------------------------------------------------- cash sweep (idle cash earning a liquid-fund rate)
def sweeping(tmp_path, rate=0.05, cash=100_000.0):
    broker, feed, clock, now, sessions = make(tmp_path, cash=cash)
    broker.cash_yield = rate
    return broker, feed, clock, now, sessions


def test_cash_sweep_is_off_by_default_and_idle_cash_earns_nothing(tmp_path):
    broker, _, _, now, _ = make(tmp_path, cash=100_000.0)
    broker.portfolio()
    now[0] = T0 + timedelta(days=365)
    assert broker.portfolio().cash == 100_000.0 and broker.summary()["interest_earned"] == 0.0


def test_idle_cash_compounds_at_the_sweep_rate_and_is_never_back_dated(tmp_path):
    broker, _, _, now, _ = sweeping(tmp_path)
    assert broker.portfolio().cash == 100_000.0  # the first read only starts the clock
    now[0] = T0 + timedelta(days=365)
    assert broker.portfolio().cash == pytest.approx(105_000.0)
    assert broker.summary()["interest_earned"] == pytest.approx(5_000.0)


def test_interest_is_credited_on_the_balance_as_it_stood_before_each_cash_change(tmp_path):
    broker, feed, _, now, _ = sweeping(tmp_path)
    broker.portfolio()
    now[0] = T0 + timedelta(days=365)
    broker.buy_with_bracket("AAA", 100, 100.0, 0.15, 1.0)  # a year on 100,000 first, then 10,000 leaves cash
    assert broker.portfolio().cash == pytest.approx(95_000.0)
    now[0] = T0 + timedelta(days=730)
    broker.sell("AAA", 100)  # a year on 95,000 before the 10,000 proceeds land; the proceeds earn nothing back-dated
    assert broker.portfolio().cash == pytest.approx(95_000.0 * 1.05 + 10_000.0)


def test_reconciliation_still_ties_out_with_interest_in_the_cash(tmp_path):
    from src.ops.reconciliation import reconcile_paper

    broker, _, _, now, sessions = sweeping(tmp_path)
    broker.portfolio()
    now[0] = T0 + timedelta(days=200)
    broker.buy_with_bracket("AAA", 10, 100.0, 0.15, 1.0)
    now[0] = T0 + timedelta(days=400)
    broker.sell("AAA", 10)
    broker.portfolio()
    result = reconcile_paper(sessions, fees=no_fees)
    assert not [f for f in result["findings"] if "cash" in f], result["findings"]


# -- stop/target replay: every bar's full range is examined, once it has finished ---------------------------------------
def replay_broker(tmp_path):
    """Bought at 09:30:00 IST (T0) with a 99.0 stop and a 105.0 target."""
    broker, feed, clock, now, sessions = make(tmp_path)
    broker.buy_with_bracket("AAA", 10, 100.0, 0.01, 0.05)
    return broker, feed, now, sessions


def last_checked(sessions):
    with sessions() as s:
        return s.get(PaperPositionRecord, "AAA").last_checked.replace(tzinfo=timezone.utc)


def test_a_breach_in_the_tail_of_a_bar_is_caught_once_the_bar_has_finished(tmp_path):
    """Regression: the bar in progress at the last look used to be dropped for good, so a stop breached later in that same
    bar was never seen (only each bar's first ~20 seconds were checked)."""
    broker, feed, now, _ = replay_broker(tmp_path)
    feed.bars["AAA"] = bar(5, 100.5, 100.8, 100.2, 100.6)  # the 09:35 bar, forming: nothing wrong yet
    now[0] = T0 + timedelta(minutes=5, seconds=20)
    assert len(broker.portfolio().positions) == 1
    feed.bars["AAA"] = bar(5, 100.5, 100.8, 98.4, 100.6)  # the same bar, finished: it dipped to 98.4 mid-bar
    now[0] = T0 + timedelta(minutes=10, seconds=20)
    assert broker.portfolio().positions == {}
    [t] = broker.trade_history()
    assert t["reason"] == "STOP" and t["exit_price"] == pytest.approx(99.0)


def test_a_bar_still_forming_is_examined_so_a_breach_is_not_delayed(tmp_path):
    broker, feed, now, _ = replay_broker(tmp_path)
    feed.bars["AAA"] = bar(5, 100.5, 100.8, 98.4, 98.9)  # already through the stop, though the bar is not over
    now[0] = T0 + timedelta(minutes=5, seconds=20)
    assert broker.portfolio().positions == {}
    assert broker.trade_history()[0]["reason"] == "STOP"


def test_a_bar_is_only_marked_as_checked_once_it_has_finished(tmp_path):
    broker, feed, now, sessions = replay_broker(tmp_path)
    feed.bars["AAA"] = pd.concat(
        [bar(5, 100.5, 100.8, 100.2, 100.6), bar(10, 100.6, 100.9, 100.3, 100.7), bar(15, 100.7, 100.9, 100.4, 100.8)]
    )
    now[0] = T0 + timedelta(minutes=15, seconds=20)  # 09:35 and 09:40 have finished, 09:45 is forming
    broker.portfolio()
    assert last_checked(sessions) == T0 + timedelta(minutes=10)  # the NEWEST finished bar: not "now", not the forming one
    now[0] = T0 + timedelta(minutes=17)
    broker.portfolio()
    assert last_checked(sessions) == T0 + timedelta(minutes=10)  # nothing new has finished: unchanged
    now[0] = T0 + timedelta(minutes=20, seconds=20)
    broker.portfolio()
    assert last_checked(sessions) == T0 + timedelta(minutes=15)  # 09:45 finished


def test_prices_printed_before_the_buy_never_trigger_the_stop(tmp_path):
    """The bar the buy happened in also contains prints from before the fill; it is skipped, the next bar is the first one."""
    broker, feed, now, _ = replay_broker(tmp_path)
    now[0] = T0 + timedelta(seconds=20)
    feed.bars["AAA"] = bar(0, 100.0, 100.4, 90.0, 100.2)  # the entry bar: a 90.0 low from before we owned it
    assert len(broker.portfolio().positions) == 1
    now[0] = T0 + timedelta(minutes=6)
    assert len(broker.portfolio().positions) == 1


# ---------------------------------------------------------------- splits, bonuses and dividends
def with_actions(tmp_path, events, **kw):
    """A broker whose corporate actions come from `events[symbol]` = (splits, dividends); counts the lookups."""
    broker, feed, clock, now, sessions = make(tmp_path, **kw)
    lookups = []

    def actions(symbol):
        lookups.append(symbol)
        return events.get(symbol, ({}, {}))

    broker.corporate_actions = actions
    return broker, feed, clock, now, sessions, lookups


def test_a_bonus_doubles_the_shares_and_halves_the_stop_instead_of_firing_it_as_a_fake_loss(tmp_path):
    from datetime import date

    broker, feed, clock, now, sessions, _ = with_actions(tmp_path, {"AAA": ({date(2026, 9, 23): 2.0}, {})})
    broker.buy_with_bracket("AAA", 10, 100.0, 0.15, 1.0)  # stop 85, target 200, bought 2026-09-21
    clock.day, now[0] = "2026-09-23", T0 + timedelta(days=2)
    feed.prices["AAA"] = 50.0  # the ex-date: the split-adjusted price halves
    feed.bars["AAA"] = bar(2 * 24 * 60 + 5, 50.0, 51.0, 49.0, 50.0)
    pf = broker.portfolio()
    with sessions() as s:
        pos = s.get(PaperPositionRecord, "AAA")
        assert (pos.qty, pos.avg_price, pos.stop, pos.target) == (20, 50.0, 42.5, 100.0)
        assert s.scalars(select(PaperTradeRecord)).all() == []  # no stop fired
    assert pf.equity == pytest.approx(1_000_000.0)  # 20 x 50 = the 1,000 it cost


def test_a_split_is_applied_once_however_often_the_account_is_read(tmp_path):
    from datetime import date

    broker, feed, clock, now, sessions, _ = with_actions(tmp_path, {"AAA": ({date(2026, 9, 23): 2.0}, {})})
    broker.buy_with_bracket("AAA", 10, 100.0, 0.15, 1.0)
    clock.day = "2026-09-23"
    for _ in range(3):
        broker.portfolio()
        broker.holdings()
    with sessions() as s:
        assert s.get(PaperPositionRecord, "AAA").qty == 20


def test_a_split_before_the_position_was_bought_does_not_apply(tmp_path):
    from datetime import date

    broker, _, clock, _, sessions, _ = with_actions(tmp_path, {"AAA": ({date(2026, 9, 21): 2.0}, {})})
    broker.buy_with_bracket("AAA", 10, 100.0, 0.15, 1.0)  # bought ON the ex-date: the price was already split
    clock.day = "2026-09-25"
    broker.portfolio()
    with sessions() as s:
        assert s.get(PaperPositionRecord, "AAA").qty == 10


def test_an_odd_ratio_keeps_whole_shares_and_the_cost_basis(tmp_path):
    from datetime import date

    broker, _, clock, _, sessions, _ = with_actions(tmp_path, {"AAA": ({date(2026, 9, 22): 1.5}, {})})  # a 1:2 bonus
    broker.buy_with_bracket("AAA", 7, 100.0, 0.15, 1.0)
    clock.day = "2026-09-22"
    broker.portfolio()
    with sessions() as s:
        pos = s.get(PaperPositionRecord, "AAA")
        assert pos.qty == 10 and pos.qty * pos.avg_price == pytest.approx(700.0)


def test_a_dividend_is_credited_on_its_ex_date_and_the_ledger_still_reconciles(tmp_path):
    from datetime import date

    from src.ops.reconciliation import reconcile_paper

    broker, _, clock, _, sessions, _ = with_actions(tmp_path, {"AAA": ({}, {date(2026, 9, 24): 4.0})}, fees=india_delivery_fees)
    broker.buy_with_bracket("AAA", 10, 100.0, 0.15, 1.0)
    cash_before = broker.portfolio().cash
    clock.day = "2026-09-24"
    assert broker.portfolio().cash == pytest.approx(cash_before + 40.0)
    assert broker.summary()["dividends_received"] == pytest.approx(40.0)
    assert not [f for f in reconcile_paper(sessions)["findings"] if "cash" in f]


def test_corporate_actions_are_looked_up_at_most_once_an_hour_per_stock(tmp_path):
    broker, _, _, _, _, lookups = with_actions(tmp_path, {})
    broker.buy_with_bracket("AAA", 10, 100.0, 0.15, 1.0)
    clock_now = [0.0]
    broker.monotonic = lambda: clock_now[0]
    broker.portfolio()
    broker.portfolio()
    clock_now[0] = 3601.0
    broker.portfolio()
    assert lookups == ["AAA", "AAA"]


def test_an_unreachable_corporate_action_source_never_breaks_the_account(tmp_path):
    broker, *_ = make(tmp_path)
    broker.corporate_actions = lambda symbol: (_ for _ in ()).throw(ConnectionError("yahoo down"))
    broker.buy_with_bracket("AAA", 10, 100.0, 0.15, 1.0)
    assert broker.portfolio().position_qty == {"AAA": 10}


def test_each_fill_records_the_bar_its_price_came_from():
    t0 = datetime(2026, 9, 21, 4, 15, tzinfo=timezone.utc)  # 09:45 IST

    class QuotingFeed(FakeFeed):
        def last_quote(self, symbol):
            return self.last_price(symbol), t0

    feed, clock = QuotingFeed({"AAA": 100.0}), FakeClock()
    now = [t0 + timedelta(minutes=3)]
    broker = PaperBroker(make_session_factory("sqlite://"), feed, clock, fees=no_fees, slippage=0.0, now_fn=lambda: now[0])
    broker.buy_with_bracket("AAA", 10, 100.0, 0.02, 0.05)
    hit = t0 + timedelta(minutes=10)
    feed.bars["AAA"] = pd.DataFrame(
        {"Open": [99.5], "High": [99.6], "Low": [97.0], "Close": [97.5]}, index=pd.DatetimeIndex([hit])
    )
    now[0] = hit + timedelta(minutes=6)
    broker.portfolio()  # settles the stop
    with broker.sessions() as s:
        [trade] = s.scalars(select(PaperTradeRecord))
    assert trade.reason == "STOP" and trade.entry_price_bar.replace(tzinfo=timezone.utc) == t0
    assert trade.exit_price_bar.replace(tzinfo=timezone.utc) == hit


def test_a_held_etf_is_topped_up_at_a_blended_price_and_the_ledger_still_ties(tmp_path):
    """The core sleeve's top-up: buy_with_bracket refuses an open position, add_to_position adds to it (2026-12-09 bug:
    after the account grew to Rs 50,000 every top-up of NIFTYBEES failed with "position already open")."""
    from src.ops.reconciliation import reconcile_paper

    broker, feed, _, _, sessions = make(tmp_path, fees=india_delivery_fees, prices={"AAA": 100.0})
    broker.buy_with_bracket("AAA", 10, 100.0, 0.90, 10.0)
    with pytest.raises(ValueError, match="already open"):
        broker.buy_with_bracket("AAA", 5, 100.0, 0.90, 10.0)
    feed.prices["AAA"] = 130.0
    fill = broker.add_to_position("AAA", 5)
    with sessions() as s:
        pos = s.get(PaperPositionRecord, "AAA")
        assert (pos.qty, round(pos.avg_price, 2), pos.stop) == (15, 110.0, 10.0)  # (10 x 100 + 5 x 130) / 15; stop kept
    assert fill.filled_qty == 5 and not [f for f in reconcile_paper(sessions)["findings"] if "cash" in f]
    with pytest.raises(ValueError, match="no position"):
        broker.add_to_position("BBB", 1)
