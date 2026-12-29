import os
import threading
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

from src.data.angel import AngelStream, BarBuilder, Instruments, TradeToTrade, bar_row, instruments, load_instruments
from src.data.angel_bars import MIN_CLEAN_DAYS, AngelBars, AngelPriceFeed, AngelTrust, agreement, clean_days
from src.data.angel_quotes import AngelQuotes, no_trade_to_trade
from src.data.india import IST
from src.database import AngelBarRecord, IntradayBarRecord, make_session_factory

DAY = "2026-10-22"


def at(h, m, s=0, day=22):
    return datetime(2026, 10, day, h, m, s, tzinfo=IST).astimezone(timezone.utc)


def test_instruments_give_every_cash_stock_a_token_and_name_the_trade_to_trade_ones():
    master = [
        {"exch_seg": "NSE", "symbol": "SBIN-EQ", "name": "SBIN", "token": "3045"},
        {"exch_seg": "NSE", "symbol": "XYZ-BE", "name": "XYZ", "token": "9"},
        {"exch_seg": "NSE", "symbol": "ABC-EQ", "name": "ABC", "token": "1"},
        {"exch_seg": "NSE", "symbol": "ABC-BE", "name": "ABC", "token": "2"},  # both lines: it can be day-traded on -EQ
        {"exch_seg": "NSE", "symbol": "GOLD-GS", "name": "GOLD", "token": "7"},
        {"exch_seg": "BSE", "symbol": "SBIN", "name": "SBIN", "token": "500112"},
    ]
    assert instruments(master) == Instruments({"SBIN": "3045", "XYZ": "9", "ABC": "1"}, frozenset({"XYZ"}))


def test_the_instrument_list_is_read_fresh_each_day_and_survives_a_failed_refresh(tmp_path, monkeypatch):
    calls = []

    def master():
        calls.append(1)
        return [{"exch_seg": "NSE", "symbol": "XYZ-BE", "name": "XYZ", "token": "9"}]

    monkeypatch.setattr("src.data.filings.scrip_master", master)
    assert load_instruments(tmp_path).trade_to_trade == {"XYZ"} and load_instruments(tmp_path).tokens == {"XYZ": "9"}
    assert len(calls) == 1  # the second read came from today's file
    os.utime(tmp_path / "angel_instruments.json", (1_000_000, 1_000_000))  # yesterday's copy

    def down():
        raise OSError("no network")

    monkeypatch.setattr("src.data.filings.scrip_master", down)
    assert load_instruments(tmp_path).tokens == {"XYZ": "9"}


def test_the_trade_to_trade_check_rereads_on_a_new_day_and_keeps_the_last_list_on_failure(monkeypatch):
    lists = [Instruments({}, frozenset({"XYZ"})), Instruments({}, frozenset({"ABC"})), None]
    day = [date(2026, 11, 3)]

    def load(_dir):
        found = lists.pop(0)
        if found is None:
            raise OSError("no list")
        return found

    monkeypatch.setattr("src.data.angel.load_instruments", load)
    check = TradeToTrade(Path("."), today=lambda: day[0])
    assert check("XYZ") and not check("ABC") and len(lists) == 2  # one read a day
    day[0] = date(2026, 11, 4)
    assert check("ABC") and not check("XYZ")
    day[0] = date(2026, 11, 5)
    assert check("ABC")


def test_a_login_refreshes_the_tokens_in_the_map_the_quotes_share(tmp_path):
    shared = {"SBIN": "1", "HFCL": "2", "OTHER": "3"}
    stream = AngelStream(
        make_session_factory(f"sqlite:///{tmp_path / 'x.db'}"),
        ["SBIN", "HFCL"],
        shared,
        refresh=lambda: {"SBIN": "1", "HFCL": "22"},
    )
    stream.refresh_tokens()
    assert (
        stream.tokens == {"SBIN": "1", "HFCL": "22"}
        and stream.symbol_of["22"] == "HFCL"
        and shared == {"SBIN": "1", "HFCL": "22"}
    )


def test_intraday_entries_refuse_a_trade_to_trade_stock_even_when_the_quotes_fail():
    def broken(symbol, price):
        raise OSError("no quote")

    check = no_trade_to_trade(broken, lambda symbol: symbol == "XYZ")
    assert "trade-to-trade" in check("XYZ", 100.0).skip
    with pytest.raises(OSError):
        check("SBIN", 100.0)  # any other stock goes on to the normal checks


def test_ticks_become_five_minute_bars_with_volume_deltas():
    b = BarBuilder()
    b.tick("A", at(9, 15, 2), 100.0, 1000)
    b.tick("A", at(9, 17), 103.0, 1500)
    b.tick("A", at(9, 19, 59), 101.0, 1800)
    b.tick("A", at(9, 20, 1), 102.0, 2000)  # opens the next bar and finishes the first
    first = b.take(at(9, 20, 2))[0]
    assert (first["open"], first["high"], first["low"], first["close"], first["volume"]) == (100.0, 103.0, 100.0, 101.0, 1800)
    b.tick("A", at(9, 24), 104.0, 2600)
    second = b.take(at(9, 25, 1))[0]  # a quiet stock's bar is finished by the clock
    assert (second["ts"], second["volume"]) == (at(9, 20), 800)


def test_a_bar_takes_the_days_extremes_that_its_ticks_missed():
    b = BarBuilder()
    # the 09:15 bar: the first snapshot comes after the open, and the day has already traded 99.0-103.0
    b.tick("A", at(9, 15, 3), 101.0, 1000, day_open=100.0, day_high=103.0, day_low=99.0)
    b.tick("A", at(9, 18), 102.0, 1500, day_open=100.0, day_high=103.5, day_low=99.0)  # a new day high between snapshots
    b.tick("A", at(9, 20, 1), 102.0, 1600, day_open=100.0, day_high=103.5, day_low=99.0)
    first = b.take(at(9, 20, 2))[0]
    assert (first["open"], first["high"], first["low"], first["close"]) == (100.0, 103.5, 99.0, 102.0)
    b.tick("A", at(9, 23), 101.5, 1700, day_open=100.0, day_high=103.5, day_low=98.5)  # a new day low in this bar
    second = b.take(at(9, 25, 1))[0]
    assert (second["high"], second["low"]) == (102.0, 98.5)  # the day high did not move: this bar's high is its own


def test_without_the_days_range_bars_come_from_the_ticks_alone():
    b = BarBuilder()
    b.tick("A", at(9, 15, 3), 101.0, 1000)
    b.tick("A", at(9, 20, 1), 102.0, 1600)
    assert (b.take(at(9, 20, 2))[0]["open"], b.take(at(9, 25, 1))[0]["high"]) == (101.0, 102.0)


def test_ticks_outside_the_session_are_ignored():
    b = BarBuilder()
    b.tick("A", at(9, 7), 100.0, 10)  # pre-open
    b.tick("A", at(15, 31), 100.0, 10)  # closing session
    assert b.take(at(16, 0)) == []


def test_a_bar_started_mid_session_is_dropped():
    b = BarBuilder()
    b.tick("A", at(13, 37), 100.0, 5_000_000)
    assert b.take(at(13, 41)) == []
    b.tick("A", at(13, 41, 5), 101.0, 5_100_000)
    assert b.take(at(13, 46))[0]["volume"] == 100_000


def tick(token, when, price, volume=500):
    return {
        "token": f'"{token}"',
        "exchange_timestamp": int(when.timestamp() * 1000),
        "last_traded_price": int(price * 100),
        "volume_trade_for_the_day": volume,
    }


def test_stream_saves_a_finished_bar_once_and_remembers_the_price(tmp_path):
    sessions = make_session_factory(f"sqlite:///{tmp_path / 'x.db'}")
    stream = AngelStream(sessions, ["SBIN"], {"SBIN": "3045", "TCS": "11536"})
    stream.on_tick(None, tick("3045", at(9, 15, 1), 100.0))
    stream.on_tick(None, tick("3045", at(9, 18), 102.0))
    stream.on_tick(None, tick("11536", at(9, 18), 5.0))  # not in the universe
    assert stream.last_price("SBIN") == 102.0 and stream.last_price("TCS") is None
    assert stream.save(at(9, 20, 1)) == 1 and stream.save(at(9, 20, 2)) == 0
    with sessions() as s:
        row = s.query(AngelBarRecord).one()
    assert (row.symbol, row.day, row.open, row.close, row.volume) == ("SBIN", DAY, 100.0, 102.0, 500)


def test_stream_is_ready_only_with_fresh_ticks_and_the_backfill(tmp_path):
    stream = AngelStream(make_session_factory(f"sqlite:///{tmp_path / 'x.db'}"), ["SBIN"], {"SBIN": "3045"})
    assert not stream.ready()
    stream.on_tick(None, tick("3045", at(9, 15, 1), 100.0))
    assert not stream.ready()  # ticks, but the day's earlier bars are not in
    stream.backfilled = True
    assert stream.ready()
    stream.last_tick -= 1000
    assert not stream.ready()


def put_bars(sessions, day, symbols, close=100.0, offset=0.0, source=None):
    start = datetime.fromisoformat(f"{day}T09:15:00+05:30").astimezone(timezone.utc)
    angel, yahoo = [], []
    for symbol in symbols:
        for i in range(4):
            ts = start + timedelta(minutes=5 * i)
            angel.append(bar_row(symbol, ts, close, close + 1, close - 1, close + offset, 1000.0, ts))
            yahoo.append(
                dict(
                    symbol=symbol,
                    ts=ts,
                    day=day,
                    open=close,
                    high=close + 1,
                    low=close - 1,
                    close=close,
                    volume=900.0,
                    source=source,
                )
            )
    with sessions() as s:
        s.bulk_insert_mappings(AngelBarRecord, angel)
        s.bulk_insert_mappings(IntradayBarRecord, yahoo)
        s.commit()


def test_agreement_and_clean_days(tmp_path):
    sessions = make_session_factory(f"sqlite:///{tmp_path / 'x.db'}")
    put_bars(sessions, "2026-10-19", ["A", "B"])
    put_bars(sessions, "2026-10-20", ["A", "B"], offset=5.0)  # Angel One's closes are 5% off
    assert clean_days(sessions) == ["2026-10-19"]
    a = pd.DataFrame({"symbol": ["A"], "ts": [1], "close": [100.0]})
    assert agreement(a, pd.DataFrame({"symbol": ["A", "B"], "ts": [1, 1], "close": [100.05, 7.0]}))["coverage"] == 0.5


class FakeStream:
    def __init__(self, ready=True):
        self.up = ready

    def ready(self):
        return self.up


def yahoo(symbols):
    idx = pd.DatetimeIndex([datetime(2026, 10, 22, 9, 15, tzinfo=IST)])
    return {
        s: pd.DataFrame({"Open": [1.0], "High": [1.0], "Low": [1.0], "Close": [1.0], "Volume": [1.0]}, index=idx)
        for s in symbols
        if s != "NONE"
    }


def test_angel_bars_serve_angel_with_a_yahoo_fallback(tmp_path):
    sessions = make_session_factory(f"sqlite:///{tmp_path / 'x.db'}")
    put_bars(sessions, "2026-10-21", ["A"])
    put_bars(sessions, DAY, ["A"])
    now = lambda: at(10, 0)  # noqa: E731
    stream = FakeStream()
    bars = AngelBars(sessions, stream, yahoo, mode="on", now_fn=now)
    out = bars(["A", "B"])
    assert list(out) == ["A", "B"]
    assert set(out["A"]["Source"]) == {"angel"} and len(out["A"]) == 8  # an earlier session and today
    assert set(out["B"]["Source"]) == {"yahoo"}  # no Angel One bars for it
    stream.up = False
    assert set(bars(["A"])["A"]["Source"]) == {"yahoo"}  # stream down: Yahoo for everything


def test_auto_mode_waits_for_enough_clean_sessions(tmp_path):
    sessions = make_session_factory(f"sqlite:///{tmp_path / 'x.db'}")
    bars = AngelBars(sessions, FakeStream(), yahoo, mode="auto", now_fn=lambda: at(10, 0))
    put_bars(sessions, DAY, ["A"], source="yahoo")
    assert not bars.trusted()
    assert not AngelBars(sessions, FakeStream(), yahoo, mode="off").trusted()
    for day in range(MIN_CLEAN_DAYS - 1):
        put_bars(sessions, f"2026-10-{12 + day:02d}", ["A"], source="yahoo")
    assert AngelBars(sessions, FakeStream(), yahoo, mode="auto", now_fn=lambda: at(10, 0)).trusted()


def full_quote(upper=110.0, bid=99.9, ask=100.1):
    return {
        "upperCircuit": upper,
        "lowerCircuit": 90.0,
        "totBuyQuan": 300,
        "totSellQuan": 100,
        "52WeekLow": 50.0,
        "52WeekHigh": 150.0,
        "depth": {"buy": [{"price": bid}], "sell": [{"price": ask}]},
    }


def make_quotes(upper=110.0, fno_fails=False, kind="Long Built Up"):
    def put_call():
        if fno_fails:
            raise RuntimeError("rate")
        return {"status": True, "data": [{"pcr": 0.8, "tradingSymbol": "SBIN27OCT26FUT"}]}

    api = SimpleNamespace(
        getMarketData=lambda mode, tokens: {"status": True, "data": {"fetched": [{**full_quote(upper), "symbolToken": "3045"}]}},
        putCallRatio=put_call,
        oIBuildup=lambda p: {
            "status": True,
            "data": [{"tradingSymbol": "SBIN27OCT26FUT", "percentChange": "4.5"}] if p["datatype"] == kind else [],
        },
    )
    quotes = AngelQuotes(lambda: api, {"SBIN": "3045"}, clock=lambda: 1e9)
    return quotes


def test_context_logs_spread_and_fno_and_skips_near_the_upper_circuit(monkeypatch):
    monkeypatch.setattr("src.data.angel_quotes.time.sleep", lambda s: None)
    ok = make_quotes().entry_context("SBIN", 100.0)
    assert ok.skip is None and ok.note["spread_pct"] == 0.2
    assert ok.note["book_imbalance"] == 0.5 and ok.note["range_52w"] == 0.5
    assert ok.note["fno"] == {"pcr": 0.8, "build_up": "Long Built Up", "oi_change_pct": 4.5}
    assert "upper circuit" in make_quotes(upper=100.5).entry_context("SBIN", 100.0).skip


def test_a_futures_short_build_up_refuses_the_long_entry(monkeypatch):
    monkeypatch.setattr("src.data.angel_quotes.time.sleep", lambda s: None)
    context = make_quotes(kind="Short Built Up").entry_context("SBIN", 100.0)
    assert "short build-up" in context.skip and context.note["fno"]["build_up"] == "Short Built Up"
    assert make_quotes(kind="Short Covering").entry_context("SBIN", 100.0).skip is None  # only new shorts count


def test_context_survives_an_fno_failure(monkeypatch):
    monkeypatch.setattr("src.data.angel_quotes.time.sleep", lambda s: None)
    context = make_quotes(fno_fails=True).entry_context("SBIN", 100.0)
    assert context.skip is None and "unavailable" in context.note["fno"]


def test_backfill_fetches_a_week_for_a_stock_with_no_history_and_only_today_for_the_rest(tmp_path, monkeypatch):
    monkeypatch.setattr("src.data.angel.time.sleep", lambda s: None)
    sessions = make_session_factory(f"sqlite:///{tmp_path / 'x.db'}")
    put_bars(sessions, "2026-10-21", ["OLD"])
    asked = {}

    def candles(params):
        asked[params["symboltoken"]] = params["fromdate"]
        return {
            "status": True,
            "data": [["2026-10-21T09:15:00+05:30", 1, 2, 0.5, 1.5, 10], ["2026-10-21T09:20:00+05:30", 1, 2, 0.5, 1.6, 20]],
        }

    stream = AngelStream(sessions, ["OLD", "NEW"], {"OLD": "1", "NEW": "2"})
    stream.api = SimpleNamespace(getCandleData=candles)
    stream.backfill(datetime(2026, 10, 22, 4, 30, tzinfo=timezone.utc))  # 10:00 IST: the market is open
    assert asked["1"].startswith("2026-10-22") and asked["2"] < asked["1"]
    assert stream.backfilled
    with sessions() as s:
        assert s.query(AngelBarRecord).filter_by(symbol="NEW").count() == 2


def test_quotes_are_fetched_fifty_to_a_request_and_shared(monkeypatch):
    monkeypatch.setattr("src.data.angel_quotes.time.sleep", lambda s: None)
    symbols = [f"S{i}" for i in range(120)]
    tokens = {s: str(i) for i, s in enumerate(symbols)}
    calls = []

    def market(mode, request):
        calls.append(len(request["NSE"]))
        return {"status": True, "data": {"fetched": [{**full_quote(), "symbolToken": t} for t in request["NSE"]]}}

    api = SimpleNamespace(
        getMarketData=market, putCallRatio=lambda: {"status": True, "data": []}, oIBuildup=lambda p: {"status": True, "data": []}
    )
    quotes = AngelQuotes(lambda: api, tokens, symbols, clock=lambda: 1e9)
    quotes.entry_context("S3", 100.0)
    quotes.entry_context("S99", 100.0)  # served from the refresh the first one caused
    assert calls == [50, 50, 20]


class Yahoo:
    def last_price(self, symbol):
        return 1.0

    def last_quote(self, symbol):
        return 1.0, at(9, 0)

    def bars_since(self, symbol, since):
        return pd.DataFrame(
            {"Open": [1.0], "High": [1.0], "Low": [1.0], "Close": [1.0], "Volume": [1.0]}, index=pd.DatetimeIndex([at(9, 0)])
        )


def test_the_price_feed_uses_a_recent_angel_bar_and_falls_back_to_yahoo(tmp_path):
    sessions = make_session_factory(f"sqlite:///{tmp_path / 'x.db'}")
    put_bars(sessions, DAY, ["A"])  # bars 09:15 to 09:30, the last one closing at 09:35
    feed = AngelPriceFeed(sessions, Yahoo(), lambda: True, now_fn=lambda: at(9, 40))
    assert feed.last_price("A") == 100.0 and feed.last_quote("A")[1] == at(9, 30)
    assert feed.last_price("B") == 1.0  # no Angel One bars for it
    late = AngelPriceFeed(sessions, Yahoo(), lambda: True, now_fn=lambda: at(11, 0))
    assert late.last_price("A") == 1.0  # the newest bar is stale
    assert AngelPriceFeed(sessions, Yahoo(), lambda: False, now_fn=lambda: at(9, 40)).last_price("A") == 1.0
    bars = feed.bars_since("A", at(9, 20))
    assert len(bars) == 2 and bars.index[0] == at(9, 25).astimezone(IST)
    assert len(feed.bars_since("A", at(9, 20) - timedelta(days=2))) == 1  # reaching back before today: Yahoo's


def test_the_trust_check_follows_the_mode(tmp_path):
    sessions = make_session_factory(f"sqlite:///{tmp_path / 'x.db'}")
    assert AngelTrust(sessions, "on")() and not AngelTrust(sessions, "off")() and not AngelTrust(sessions, "auto")()


def test_the_login_is_announced_once_a_day(tmp_path):
    sent = []
    stream = AngelStream(make_session_factory(f"sqlite:///{tmp_path / 'x.db'}"), ["SBIN"], {"SBIN": "3045"}, notify=sent.append)
    stream._tell_login()
    stream._tell_login()
    assert len(sent) == 1 and "logged in" in sent[0] and "1 stocks" in sent[0]


def test_before_the_open_the_backfill_asks_only_for_stocks_without_history_and_the_feed_is_ready_at_once(tmp_path, monkeypatch):
    """The range for today has not begun, so asking for it fails; three retries on every stock kept the stream 'not ready',
    and every 09:30 entry on Yahoo's bars, until about 10:05 (2026-11-03)."""
    monkeypatch.setattr("src.data.angel.time.sleep", lambda s: None)
    sessions = make_session_factory(f"sqlite:///{tmp_path / 'x.db'}")
    put_bars(sessions, "2026-10-21", ["OLD"])
    asked = []

    def candles(params):
        asked.append(params["symboltoken"])
        return {"status": True, "data": []}

    stream = AngelStream(sessions, ["OLD", "NEW"], {"OLD": "1", "NEW": "2"})
    stream.api = SimpleNamespace(getCandleData=candles)
    stream.backfill(datetime(2026, 10, 22, 3, 16, tzinfo=timezone.utc))  # 08:46 IST
    assert asked == ["2"] and stream.backfilled


def one_bar(model, symbol, when, close, **extra):
    ts = when.astimezone(timezone.utc)
    prices = dict(open=close, high=close, low=close, close=close, volume=1.0)
    return model(symbol=symbol, ts=ts, day=when.date().isoformat(), **prices, **extra)


def cut_feed(tmp_path):
    """The stream stopped at 11:35 yesterday at 100; the archive has A's real close, 110. B is not archived."""
    sessions = make_session_factory(f"sqlite:///{tmp_path / 'x.db'}")
    with sessions() as s:
        for symbol in ("A", "B"):
            s.add(one_bar(AngelBarRecord, symbol, at(11, 35, day=21).astimezone(IST), 100.0, seen_at=at(11, 40, day=21)))
            s.add(one_bar(AngelBarRecord, symbol, at(9, 15).astimezone(IST), 111.0, seen_at=at(9, 20)))
        for when, close in ((at(11, 35, day=21), 100.0), (at(15, 25, day=21), 110.0)):
            s.add(one_bar(IntradayBarRecord, "A", when.astimezone(IST), close, source="yahoo"))
        s.commit()
    return sessions


def test_yesterdays_close_is_the_close_and_not_the_last_price_before_the_stream_was_cut(tmp_path):
    out = AngelBars(cut_feed(tmp_path), FakeStream(), yahoo, mode="on", now_fn=lambda: at(9, 30))(["A", "B"])
    a = out["A"]
    assert list(a["Close"]) == [100.0, 110.0, 111.0] and list(a["Source"]) == ["angel", "yahoo", "angel"]
    assert set(out["B"]["Source"]) == {"yahoo"}  # its close is unknown here: the whole stock is read from Yahoo


def test_a_session_the_stream_missed_completely_still_gives_the_close(tmp_path):
    sessions = make_session_factory(f"sqlite:///{tmp_path / 'x.db'}")
    with sessions() as s:
        s.add(one_bar(AngelBarRecord, "A", at(15, 25, day=20).astimezone(IST), 90.0, seen_at=at(15, 30, day=20)))
        s.add(one_bar(AngelBarRecord, "A", at(9, 15).astimezone(IST), 111.0, seen_at=at(9, 20)))
        s.add(one_bar(IntradayBarRecord, "A", at(15, 25, day=21).astimezone(IST), 110.0, source="yahoo"))
        s.commit()
    out = AngelBars(sessions, FakeStream(), yahoo, mode="on", now_fn=lambda: at(9, 30))(["A"])
    assert list(out["A"]["Close"]) == [90.0, 110.0, 111.0]


def test_a_silent_stream_is_dropped_only_in_a_session_that_has_had_prices(tmp_path):
    stream = AngelStream(make_session_factory(f"sqlite:///{tmp_path / 'x.db'}"), ["SBIN"], {"SBIN": "3045"})
    assert not stream._silent(at(11, 0))  # a holiday: no price today
    stream.on_tick(None, tick("3045", at(10, 59), 100.0))
    assert not stream._silent(at(11, 0))
    stream.last_tick -= 1000
    assert stream._silent(at(11, 0)) and not stream._silent(at(15, 35))
    assert not stream._silent(at(11, 0, day=23))


def test_a_closed_connection_ends_the_stream_and_saves_no_half_built_bar(tmp_path, monkeypatch):
    """With the real SmartApi class and websocket-client: SmartApi's own close handler raises, so the drop went unnoticed."""
    import src.data.angel as module

    monkeypatch.setenv("ANGEL_API_KEY", "k")
    monkeypatch.setenv("ANGEL_CLIENT_CODE", "c")
    monkeypatch.setattr(module, "login", lambda: (None, "jwt", "feed"))
    monkeypatch.setattr(module, "SWEEP", 0.01)
    stream = AngelStream(make_session_factory(f"sqlite:///{tmp_path / 'x.db'}"), ["SBIN"], {"SBIN": "3045"})
    monkeypatch.setattr(stream, "backfill", lambda: None)
    monkeypatch.setattr(stream, "_in_hours", lambda: True)
    saved = []
    monkeypatch.setattr(stream, "save", lambda now=None: saved.append(now))
    held = threading.Event()

    def run_forever(app, **_):
        app._callback(app.on_close, 1000, "bye")  # as websocket-client reports a close
        held.wait(5)  # even if the connection thread itself lingers

    monkeypatch.setattr("websocket.WebSocketApp.run_forever", run_forever)
    worker = threading.Thread(target=stream._stream, daemon=True)
    worker.start()
    worker.join(3)
    held.set()
    assert not worker.is_alive() and not stream.ready()
    assert not [now for now in saved if now is not None]


def test_the_backfill_of_a_dropped_connection_does_not_mark_the_new_one_ready(tmp_path, monkeypatch):
    monkeypatch.setattr("src.data.angel.CANDLE_PACE", 0)
    stream = AngelStream(make_session_factory(f"sqlite:///{tmp_path / 'x.db'}"), ["SBIN"], {"SBIN": "3045"})

    def candles(_request):
        stream.connection += 1  # the stream reconnects meanwhile
        return {"data": []}

    stream.api = SimpleNamespace(getCandleData=candles)
    stream.backfill(now=at(8, 50))
    assert not stream.backfilled
