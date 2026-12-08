"""Research only: the simulator can book half a position's profit at a target and let the rest run."""

import pandas as pd
import pytest

from src.config import RiskLimits
from src.engine.enums import Action
from src.research.backtest import simulate


def bars(rows):
    index = pd.bdate_range("2026-01-05", periods=len(rows))
    return pd.DataFrame(rows, index=index, columns=["Open", "High", "Low", "Close"]).assign(Volume=1_000)


def run(rows, **kw):
    frame = bars(rows)
    signals = {"AAA": {frame.index[0]: (Action.BUY, 1.0)}}
    return simulate({"AAA": frame}, signals, RiskLimits(), trend_exit=False, **kw)


RISE = [(100, 100, 100, 100), (100, 101, 99, 100), (105, 135, 104, 132), (132, 133, 120, 125)]


def test_half_the_shares_are_sold_at_the_target_and_the_rest_stays_open():
    res = run(RISE, partial_at=0.30)
    (trade,) = res.trades
    assert trade.reason == "PARTIAL" and trade.exit_price == pytest.approx(130.0)
    assert trade.qty == 25 and res.open_at_end == 1  # 5% of 100,000 at 100: 50 shares, 25 sold
    assert res.equity.iloc[-1] == pytest.approx(100_000 + 25 * 30 + 25 * 25)


def test_the_half_is_sold_only_once_and_at_the_open_when_it_gaps_above():
    gap = RISE[:2] + [(140, 142, 138, 140), (150, 160, 149, 155)]
    res = run(gap, partial_at=0.30)
    assert [(t.reason, t.exit_price) for t in res.trades] == [("PARTIAL", 140.0)]


def test_without_the_option_nothing_is_sold():
    assert run(RISE).trades == []


def turn_bars(tail):
    rows = [(200, 200, 200, 200)] * 210 + [(100, 100, 100, 100)] * 60 + [(105, 105, 105, 105)] * 3 + tail
    return bars(rows)


def run_turn(tail, **kw):
    frame = turn_bars(tail)
    signals = {"AAA": {frame.index[270]: (Action.BUY, 1.0)}}  # bought at 105: over its 50-day, under its 200-day
    return simulate({"AAA": frame}, signals, RiskLimits(), **kw)


def test_a_turner_is_sold_at_once_by_the_live_exit_but_kept_with_the_turn_exit():
    assert [t.reason for t in run_turn([]).trades] == ["SIGNAL"]  # the live 200-day exit
    kept = run_turn([], turn_exit_ma=50)
    assert kept.trades == [] and kept.open_at_end == 1


def test_a_turner_is_sold_after_a_close_under_its_50_day_average():
    res = run_turn([(95, 95, 95, 95), (95, 95, 95, 95)], turn_exit_ma=50)
    (trade,) = res.trades
    assert trade.reason == "SIGNAL" and trade.exit_price == pytest.approx(95.0)


def test_a_per_entry_stop_replaces_the_fixed_one():
    rows = [(100, 100, 100, 100), (100, 101, 99, 100), (99, 99, 89, 90), (90, 91, 80, 85)]
    fixed = run(rows)  # the fixed 15% stop at 85 is not reached until the last bar's low of 80
    tight = run(rows, stop_pct_fn=lambda sym, day: 0.05)  # 5% under 100: hit on the third bar
    assert [t.exit_price for t in tight.trades] == [pytest.approx(95.0)]
    assert [t.exit_price for t in fixed.trades] == [pytest.approx(85.0)]
