"""REAL money, swing only (src.real): Angel One holds what the swing paper account holds, same shares, LIMIT delivery only."""

import re
from datetime import datetime, timedelta, timezone
from pathlib import Path

from src.data.india import IST
from src.database import RealOrderRecord, make_session_factory
from src.real.mirror import RealMirror
from src.real.orders import AngelOrders, to_tick

TODAY = datetime.now(IST).date().isoformat()
NOW = datetime.now(timezone.utc)


class FakeApi:
    def __init__(self, ltp=80.0, cash=5000.0, status="complete", refuse=False, broker_held=None):
        self.ltp, self.cash, self.final, self.refuse = ltp, cash, status, refuse
        self.broker_held = broker_held  # None: whatever was bought here
        self.placed, self.cancelled = [], []

    def ltpData(self, exchange, tradingsymbol, token):
        return {"status": True, "data": {"ltp": self.ltp}}

    def rmsLimit(self):
        return {"status": True, "data": {"availablecash": str(self.cash)}}

    def estimateCharges(self, params):
        return {"status": True, "data": {"summary": {"total_charges": 0.38}}}

    def placeOrderFullResponse(self, params):
        if self.refuse:
            return {"status": False, "message": "Order not allowed from this IP", "errorcode": "AB4036"}
        self.placed.append(dict(params))
        return {"status": True, "data": {"orderid": f"O{len(self.placed)}"}}

    def orderBook(self):
        p = self.placed[-1]
        filled = p["quantity"] if self.final == "complete" else "0"
        oid = f"O{len(self.placed)}"
        return {"data": [{"orderid": oid, "status": self.final, "filledshares": filled, "averageprice": p["price"], "text": ""}]}

    def cancelOrder(self, order_id, variety):
        self.cancelled.append(order_id)
        self.final = "cancelled"
        return {"status": True}

    def holding(self):
        return {"status": True, "data": []}

    def position(self):
        if self.broker_held is not None:
            qty = self.broker_held
        else:
            qty = sum(
                int(p["quantity"]) * (1 if p["transactiontype"] == "BUY" else -1)
                for p in self.placed
                if p["tradingsymbol"] == "NHPC-EQ"
            )
        return {"status": True, "data": [{"tradingsymbol": "NHPC-EQ", "producttype": "DELIVERY", "netqty": str(qty)}]}


class FakeControl:
    def __init__(self, paused=False):
        self.flags, self.paused = {}, paused

    def get_flag(self, key):
        return self.flags.get(key)

    def set_flag(self, key, value):
        self.flags[key] = value

    def is_paused(self):
        return self.paused


def paper(symbol="NHPC", qty=20, opened=NOW):
    return {"symbol": symbol, "qty": qty, "opened_at": opened}


def mirror(
    tmp_path,
    api=None,
    holdings=None,
    control=None,
    is_open=True,
    active=True,
    test=False,
    clock=None,
    budget=50_000.0,
    capital=50_000.0,
):
    """A mirror at ratio 1 by default (budget = paper capital), so a test reads paper shares as real shares."""
    api = api or FakeApi()
    box = {"h": holdings if holdings is not None else [paper()]}
    notes = []
    m = RealMirror(
        AngelOrders(lambda: api, lambda: {"NHPC": "17400", "IRFC": "2029", "NIFTYBEES": "1"}, sleep=lambda s: None),
        make_session_factory(f"sqlite:///{tmp_path / 'real.db'}"),
        control or FakeControl(),
        lambda: box["h"],
        lambda: is_open,
        lambda: TODAY,
        active=active,
        test_enabled=test,
        test_max=100.0,
        budget=budget,
        paper_capital=lambda: capital,
        core=("NIFTYBEES",),
        notify=notes.append,
        **({"clock": clock} if clock else {}),
    )
    return m, api, box, notes


def rows(m):
    with m.sessions() as s:
        return s.query(RealOrderRecord).order_by(RealOrderRecord.id).all()


def test_prices_move_onto_the_tick_grid_against_us():
    assert to_tick(80.401, "BUY") == 80.45 and to_tick(80.449, "SELL") == 80.4
    assert to_tick(79.6, "SELL") == 79.6 and to_tick(80 * 1.005, "BUY") == 80.4  # no floating-point drift


def test_off_sends_nothing(tmp_path):
    m, api, _, _ = mirror(tmp_path, active=False)
    m.sync()
    assert not api.placed and "The real test is off" in m.test_command("/real_test NHPC")


def test_a_paper_buy_today_is_bought_for_real_with_the_same_shares_as_a_limit_delivery_order(tmp_path):
    m, api, _, notes = mirror(tmp_path)
    m.sync()
    p = api.placed[0]
    assert (p["ordertype"], p["producttype"], p["transactiontype"], p["variety"]) == ("LIMIT", "DELIVERY", "BUY", "NORMAL")
    assert float(p["price"]) == 80.4 and p["quantity"] == "20"  # the paper account's 20 shares
    assert m.held() == {"NHPC": 20} and rows(m)[0].status == "FILLED" and "FILLED" in notes[-1]
    m.sync()
    assert len(api.placed) == 1  # already equal: nothing more


def test_the_real_shares_follow_the_paper_account_down_and_out(tmp_path):
    m, api, box, _ = mirror(tmp_path)
    m.sync()
    box["h"] = [paper(qty=12)]  # the paper account sold part
    m.sync()
    assert api.placed[-1]["transactiontype"] == "SELL" and api.placed[-1]["quantity"] == "8" and m.held() == {"NHPC": 12}
    box["h"] = []  # trend exit, stop, /sell (a later day in life; here the per-day limit is per side and stock)
    with m.sessions() as s:
        for r in s.query(RealOrderRecord):
            r.created_at = NOW - timedelta(days=1)
        s.commit()
    m.sync()
    p = api.placed[-1]
    assert p["transactiontype"] == "SELL" and float(p["price"]) == 79.6 and p["quantity"] == "12" and m.held() == {}


def test_a_sell_never_exceeds_what_angel_one_shows(tmp_path):
    m, api, box, notes = mirror(tmp_path)
    m.sync()
    api.broker_held = 0  # e.g. sold by hand in the app
    box["h"] = []
    m.sync()
    assert len(api.placed) == 1 and "no NHPC shares" in notes[-1]


def test_stocks_opened_before_today_are_not_bought_but_the_core_etfs_are_followed(tmp_path):
    old = NOW - timedelta(days=3)
    m, api, _, _ = mirror(tmp_path, holdings=[paper("IRFC", opened=old), paper("NIFTYBEES", qty=10, opened=old)])
    m.sync()
    assert [(p["tradingsymbol"], p["quantity"]) for p in api.placed] == [("NIFTYBEES-EQ", "10")]


def test_the_real_account_is_the_paper_one_times_budget_over_capital(tmp_path):
    m, api, _, _ = mirror(tmp_path, budget=20_000.0, capital=50_000.0)  # ratio 0.4
    m.sync()
    assert m.ratio() == 0.4 and api.placed[0]["quantity"] == "8" and m.held() == {"NHPC": 8}  # 20 paper shares x 0.4


def test_a_stock_under_one_share_at_the_ratio_is_skipped_once_and_told(tmp_path):
    m, api, _, notes = mirror(tmp_path, holdings=[paper(qty=1)], budget=20_000.0, capital=50_000.0)  # 1 x 0.4 rounds to 0
    m.sync()
    m.sync()
    assert not api.placed and [r.status for r in rows(m)] == ["SKIPPED"] and "under one share" in notes[-1]


def test_real_positions_never_cost_more_than_the_budget(tmp_path):
    m, api, _, notes = mirror(
        tmp_path, api=FakeApi(cash=100_000.0), holdings=[paper(qty=300)], budget=20_000.0, capital=20_000.0
    )  # Angel One holds more than the budget: only Rs 20,000 is used  # 300 x Rs 80.4 > 20,000
    m.sync()
    assert api.placed[0]["quantity"] == "248" and m.cost() <= 20_000.0  # Rs 20,000 // Rs 80.40
    assert "Budget Rs 20,000" in m.status()


def test_buys_stop_on_real_stop_pause_closed_market_and_no_cash(tmp_path):
    for i, kw in enumerate([{"control": FakeControl(paused=True)}, {"is_open": False}, {"api": FakeApi(cash=10.0)}]):
        (tmp_path / str(i)).mkdir()
        m, api, _, _ = mirror(tmp_path / str(i), **kw)
        m.sync()
        assert not api.placed, kw
    (tmp_path / "s").mkdir()
    m, api, _, _ = mirror(tmp_path / "s")
    assert "STOPPED" in m.stop()
    m.sync()
    assert not api.placed


def test_real_stop_still_lets_the_sell_follow_the_paper_account(tmp_path):
    m, api, box, _ = mirror(tmp_path)
    m.sync()
    m.stop()
    box["h"] = []
    m.sync()
    assert api.placed[-1]["transactiontype"] == "SELL"


def test_a_refused_or_unfilled_buy_is_recorded_and_not_retried_the_same_day(tmp_path):
    m, api, _, notes = mirror(tmp_path, api=FakeApi(refuse=True))
    m.sync()
    m.sync()
    assert [r.status for r in rows(m)] == ["REJECTED"] and "IP" in notes[-1]
    (tmp_path / "u").mkdir()
    m, api, _, _ = mirror(tmp_path / "u", api=FakeApi(status="open"))
    m.sync()
    m.sync()
    assert api.cancelled == ["O1"] and len(api.placed) == 1 and m.held() == {}


def test_a_broker_failure_never_reaches_the_swing_loop(tmp_path):
    class Broken(FakeApi):
        def ltpData(self, *a):
            raise ConnectionError("down")

    m, _, _, notes = mirror(tmp_path, api=Broken())
    m.sync()  # no exception
    assert "Paper trading is unaffected" in notes[-1]


def test_the_manual_test_previews_then_places_a_100_rupee_order_once_a_day(tmp_path):
    m, api, _, _ = mirror(tmp_path, active=False, test=True, holdings=[])
    assert "REAL MONEY TEST" in m.test_command("/real_test NHPC") and not api.placed
    assert "FILLED" in m.test_command("/real_test NHPC")
    assert api.placed[0]["quantity"] == "1" and m.held("test") == {"NHPC": 1} and m.held() == {}
    assert "used up" in m.test_command("/real_test NHPC")
    m.test_command("/real_test_sell NHPC")
    m.test_command("/real_test_sell NHPC")
    assert api.placed[-1]["transactiontype"] == "SELL" and m.held("test") == {}
    (tmp_path / "d").mkdir()
    dear, _, _, _ = mirror(tmp_path / "d", api=FakeApi(ltp=400.0), test=True)
    assert "over REAL_TEST_MAX" in dear.test_command("/real_test NHPC")


def test_the_mirror_never_sells_the_test_shares(tmp_path):
    m, api, box, _ = mirror(tmp_path, test=True, holdings=[])
    m.test_command("/real_test NHPC")
    m.test_command("/real_test NHPC")
    box["h"] = [paper(qty=3)]
    m.sync()
    box["h"] = []
    with m.sessions() as s:
        for r in s.query(RealOrderRecord):
            r.created_at = NOW - timedelta(days=1)
        s.commit()
    m.sync()
    assert api.placed[-1]["quantity"] == "3" and m.held("test") == {"NHPC": 1}


def test_only_the_swing_bot_can_reach_real_money():
    """No intraday, gap, news or broker-calls code imports src.real; only the swing bootstrap and wiring do."""
    importers = {
        str(p)
        for p in Path("src").rglob("*.py")
        if re.search(r"^\s*from src\.real|^\s*import src\.real", p.read_text(), re.M) and not str(p).startswith("src/real")
    }
    assert importers == {"src/app/bootstrap.py", "src/app/wiring.py"}
    for p in ("src/app/intraday_cli.py", "main.py"):
        assert "real_mirror" not in Path(p).read_text() and "build_real" not in Path(p).read_text()


def test_both_flags_off_or_a_dry_run_builds_nothing():
    from src.app.wiring import build_real_mirror
    from src.config import Settings

    assert build_real_mirror(Settings(real_trading=False, real_test=False, dry_run=False), None, None, print) is None
    assert build_real_mirror(Settings(real_trading=True, real_test=True, dry_run=True), None, None, print) is None
