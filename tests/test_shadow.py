import json

import pandas as pd
import pytest

from src.research.shadow import (
    COST_2X_PCT,
    COST_PCT,
    DRIFT_HOLD,
    FILING_RULES,
    Stats,
    ai_cells,
    ai_verdict,
    catalyst_verdict,
    drift_candidates,
    drift_trades,
    drift_verdict,
    filing_rule,
    filing_trades,
    filing_verdict,
    follow_filings,
    profit_rise_crore,
    results_gap_trades,
    results_gap_verdict,
    results_verdict,
    score_signal,
    stats,
    unrecorded_entries,
    with_catalyst,
)

IST = "Asia/Kolkata"


def t(hm):
    return pd.Timestamp(f"2026-11-04 {hm}", tz=IST)


def session(rows):
    return pd.DataFrame([{"t": t(hm), "high": h, "low": low, "close": c} for hm, h, low, c in rows])


def test_a_signal_is_scored_with_the_stop_first_and_nothing_from_its_own_bar():
    bars = session([("09:30", 500, 1, 100), ("09:35", 101, 99.5, 100), ("09:40", 104, 95, 100)])
    kind, net = score_signal(bars, t("09:30"), 100.0, 98.0, 104.0)
    assert kind == "STOP" and abs(net - (-2.0 - COST_PCT)) < 1e-9  # both touched: the stop
    won = session([("09:35", 104.5, 99, 104)])
    kind, net = score_signal(won, t("09:30"), 100.0, 98.0, 104.0)
    assert kind == "TARGET" and abs(net - (4.0 - COST_PCT)) < 1e-9
    held = session([("09:35", 101, 99, 100), ("15:10", 101, 99, 101), ("15:15", 200, 1, 150)])
    kind, net = score_signal(held, t("09:30"), 100.0, 98.0, 104.0)
    assert kind == "CLOSE" and abs(net - (1.0 - COST_PCT)) < 1e-9  # the square-off bar is not used
    assert score_signal(session([("09:30", 1, 1, 1)]), t("09:30"), 100.0, 98.0, 104.0) is None


def test_only_news_published_before_the_signal_counts():
    signals = pd.DataFrame(
        [
            {"symbol": "A", "day": "2026-11-04", "bar_time": t("09:30")},
            {"symbol": "B", "day": "2026-11-04", "bar_time": t("09:30")},
            {"symbol": "C", "day": "2026-11-04", "bar_time": t("09:30")},
        ]
    )
    filings = pd.DataFrame(
        [
            {"symbol": "A", "session": "2026-11-04", "published": t("09:34")},  # known when the 09:30-09:35 bar closed
            {"symbol": "B", "session": "2026-11-04", "published": t("11:00")},  # after the signal
        ]
    )
    assert with_catalyst(signals, filings).tolist() == [True, False, False]


def test_stats_cluster_by_date():
    frame = pd.DataFrame({"day": ["d1", "d1", "d2", "d3", "d4"], "net": [1.0, 3.0, 2.0, 1.0, 3.0]})
    s = stats(frame)
    assert s.n == 5 and s.dates == 4 and s.first_half == 2.0 and s.second_half == 2.0
    assert stats(frame.iloc[:0]).n == 0


def good(n=120, dates=40, mean=0.5, t=3.0, first=0.4, second=0.6):
    return Stats(n, dates, mean, 0.5, t, first, second)


def test_the_news_gate_needs_enough_evidence_and_every_condition():
    rest = good(mean=-0.1)
    assert catalyst_verdict(good(n=50), rest).startswith("RUNNING")
    assert catalyst_verdict(good(dates=10), rest).startswith("RUNNING")
    assert catalyst_verdict(good(), rest).startswith("PASS")
    for failing in (good(t=1.0), good(first=-0.1), good(mean=-0.2)):
        assert catalyst_verdict(failing, rest).startswith("FAIL")


def test_ai_cells_leave_out_held_stocks_and_keep_the_last_decision_of_a_bar():
    decisions = pd.DataFrame(
        [
            {"symbol": "A", "bar_date": "d1", "rule_action": "BUY", "final_action": "HOLD", "candidate_source": "screener"},
            {"symbol": "A", "bar_date": "d1", "rule_action": "BUY", "final_action": "BUY", "candidate_source": "screener"},
            {"symbol": "B", "bar_date": "d1", "rule_action": "BUY", "final_action": "BUY", "candidate_source": "held"},
        ]
    )
    outcomes = pd.DataFrame(
        [{"symbol": "A", "bar_date": "d1", "gross_return": 0.1}, {"symbol": "B", "bar_date": "d1", "gross_return": 0.2}]
    )
    cells = ai_cells(decisions, outcomes)
    assert cells["symbol"].tolist() == ["A"] and cells["cell"].tolist() == ["buy / AI buy"]


def test_the_ai_gate_scores_each_disagreement_from_the_ais_side():
    def cells(n, ai_right):
        rows = []
        for i in range(n):
            ai_buys = i % 2 == 0
            move = (0.05 if ai_buys else -0.05) * (1 if ai_right else -1) + (0.001 if i % 3 else 0)
            rows.append(
                {
                    "day": f"d{i % 30}",
                    "rule_action": "HOLD" if ai_buys else "BUY",
                    "final_action": "BUY" if ai_buys else "HOLD",
                    "gross_return": move,
                }
            )
        return pd.DataFrame(rows)

    assert ai_verdict(cells(50, True)).startswith("RUNNING")
    assert ai_verdict(cells(120, True)).startswith("PASS")
    assert ai_verdict(cells(120, False)).startswith("FAIL")


def test_entries_without_an_order_are_found():
    assert unrecorded_entries([("A", "d1"), ("B", "d1")], [("A", "d1"), ("B", "d2")]) == [("B", "d1")]


def day_bars(symbol, day, opens, closes):
    return [
        {"symbol": symbol, "day": day, "t": pd.Timestamp(f"{day} {hm}", tz=IST), "open": o, "close": c}
        for hm, o, c in zip(("09:15", "09:20", "15:10", "15:15"), opens, closes)
    ]


def test_a_filing_is_followed_from_the_first_bar_after_it_was_seen_and_only_through_finished_sessions():
    rows = []
    for symbol, base in (("A", 100.0), ("B", 200.0), ("C", 300.0)):
        grow = 1.1 if symbol == "A" else 1.0
        rows += day_bars(symbol, "2026-11-02", [base] * 4, [base] * 3 + [999.0])  # the 15:15 bar is after the square-off
        rows += day_bars(symbol, "2026-11-03", [base] * 4, [base * grow] * 4)
        rows += day_bars(symbol, "2026-11-04", [base] * 4, [base * 5] * 4)  # still running: never an exit
    filings = pd.DataFrame(
        [
            {
                "symbol": "A",
                "session": "2026-11-02",
                "seen": pd.Timestamp("2026-11-02 09:17", tz=IST),
                "event_type": "results",
                "direction": "up",
                "material": True,
            },
            {
                "symbol": "A",
                "session": "2026-11-02",
                "seen": pd.Timestamp("2026-11-02 10:00", tz=IST),
                "event_type": "routine",
                "direction": "none",
                "material": False,
            },
            {
                "symbol": "B",
                "session": "2026-11-03",
                "seen": pd.Timestamp("2026-11-02 20:00", tz=IST),
                "event_type": "order_win",
                "direction": "up",
                "material": False,
            },
        ]
    )
    out = follow_filings(filings, pd.DataFrame(rows), "2026-11-04").set_index("symbol")
    assert list(out.index) == ["A", "B"] and out.loc["A", "event_type"] == "results"  # the stock's first filing of the session
    assert out.loc["A", "day"] == "2026-11-02" and out.loc["A", "ret_0"] == 0.0
    assert abs(out.loc["A", "ret_1"] - 10.0) < 1e-9 and pd.isna(out.loc["A"].get("ret_3"))  # no session past the data
    assert abs(out.loc["A", "mkt_1"]) < 1e-9  # the median stock did not move
    assert out.loc["B", "day"] == "2026-11-03"  # seen after hours: entered next session


def test_the_results_gate_needs_enough_results_and_an_edge_beyond_the_market():
    assert results_verdict(good(n=50), good(n=50)).startswith("RUNNING")
    assert results_verdict(good(), good(t=3.0)).startswith("PASS")
    assert results_verdict(good(), good(t=2.0)).startswith("FAIL")
    assert results_verdict(good(mean=-0.1), good()).startswith("FAIL")
    assert results_verdict(good(), good(first=-0.1)).startswith("FAIL")


def _session(day, symbol, price, last, *, locked=False):
    """09:15 to 15:25 in 5-minute bars, flat at `price` until the 10:00 bar, then at `last`."""
    rows = []
    for t in pd.date_range(f"{day} 09:15", f"{day} 15:25", freq="5min", tz="Asia/Kolkata"):
        level = price if t.strftime("%H:%M") < "10:00" else last
        spread = 0.0 if locked else 0.5
        rows.append(dict(symbol=symbol, day=day, t=t, open=level, high=level + spread, low=level - spread, close=level))
    return rows


def _market(stocks):
    """Each stock: (previous close, price from the open, price from 10:00), beside two flat stocks."""
    frames = []
    for symbol, (close, opened, last) in {**stocks, "M1": (100, 100, 100), "M2": (100, 100, 100)}.items():
        frames += _session("2026-11-04", symbol, close, close) + _session("2026-11-05", symbol, opened, last)
    return pd.DataFrame(frames)


def _filing(symbol, direction, at="2026-11-05 09:40", material=True):
    seen = pd.Timestamp(at, tz="Asia/Kolkata")
    return dict(symbol=symbol, session=seen.date().isoformat(), seen=seen, direction=direction, material=material)


def test_filing_rule_picks_the_side_from_the_move():
    assert filing_rule("up", 0.5) == (FILING_RULES[0], 1)
    assert filing_rule("up", 2.0) is None
    assert filing_rule("up", 3.0) == (FILING_RULES[1], -1)
    assert filing_rule("down", 9.0) == (FILING_RULES[2], -1)
    assert filing_rule("none", 0.0) is None


def test_filing_trades_long_and_short_results():
    bars = _market({"AAA": (100, 100, 102), "BBB": (100, 105, 100)})
    done = filing_trades(pd.DataFrame([_filing("AAA", "up"), _filing("BBB", "up")]), bars, "2026-11-06")
    long = done[done["symbol"] == "AAA"].iloc[0]
    assert long["rule"] == FILING_RULES[0] and long["side"] == 1
    assert long["gross"] == pytest.approx(2.0)
    assert long["net"] == pytest.approx(2.0 - COST_PCT)
    assert long["net_2x"] == pytest.approx(2.0 - COST_2X_PCT)
    short = done[done["symbol"] == "BBB"].iloc[0]
    assert short["rule"] == FILING_RULES[1] and short["side"] == -1
    assert short["ahead"] == pytest.approx(5.0)
    assert short["gross"] == pytest.approx(100 * (1 - 100 / 105))


def test_filing_trades_skips_what_could_not_be_traded():
    bars = _market({"AAA": (100, 100, 102)})
    locked = pd.DataFrame(_session("2026-11-04", "LOCK", 100, 100) + _session("2026-11-05", "LOCK", 100, 100, locked=True))
    both = pd.concat([bars, locked])
    filings = [_filing("LOCK", "up"), _filing("AAA", "up", material=False)]
    assert filing_trades(pd.DataFrame(filings), both, "2026-11-06").empty
    assert filing_trades(pd.DataFrame([_filing("AAA", "up")]), bars, "2026-11-05").empty  # the session has not finished


def test_filing_seen_late_goes_to_the_next_session_and_no_further():
    bars = _market({"AAA": (100, 100, 102)})
    late = filing_trades(pd.DataFrame([_filing("AAA", "up", at="2026-11-04 15:00")]), bars, "2026-11-06")
    assert len(late) == 1 and late.iloc[0]["day"] == "2026-11-05"
    third = pd.DataFrame(_session("2026-11-06", "M1", 100, 100) + _session("2026-11-06", "AAA", 100, 102))
    gap = pd.concat([bars[~((bars["symbol"] == "AAA") & (bars["day"] == "2026-11-05"))], third])
    stale = filing_trades(pd.DataFrame([_filing("AAA", "up", at="2026-11-04 15:00")]), gap, "2026-11-07")
    assert stale.empty  # no bars next session: two sessions on, the news is old


def test_filing_verdict_gate():
    good = Stats(120, 35, 0.5, 0.6, 3.0, 0.4, 0.6)
    assert filing_verdict(good, good, good).startswith("PASS")
    assert filing_verdict(Stats(99, 35, 0.5, 0.6, 3.0, 0.4, 0.6), good, good).startswith("RUNNING")
    assert filing_verdict(Stats(120, 29, 0.5, 0.6, 3.0, 0.4, 0.6), good, good).startswith("RUNNING")
    assert filing_verdict(good, Stats(120, 35, 0.5, 0.6, 2.5, 0.4, 0.6), good).startswith("FAIL")
    assert filing_verdict(good, Stats(120, 35, 0.5, 0.6, 3.0, -0.1, 0.6), good).startswith("FAIL")
    assert filing_verdict(good, good, Stats(120, 35, -0.1, 0.6, 3.0, 0.4, 0.6)).startswith("FAIL")


def _numbers(now, before, written="Rs crore"):
    return json.dumps({"profit_quarter": now, "profit_year_ago": before, "as_written": written})


def test_profit_rise_reads_the_unit_from_the_words():
    assert profit_rise_crore(_numbers(200, 100)) == pytest.approx(100)
    assert profit_rise_crore(_numbers(39150, 31750, "PAT 39150 vs 31750 (Rs in lakhs)")) == pytest.approx(74)
    assert profit_rise_crore(_numbers(2000, 1000, "Rs million")) == pytest.approx(100)
    assert profit_rise_crore(_numbers(200, 100, "no unit given")) is None
    assert profit_rise_crore(_numbers(None, 100)) is None
    assert profit_rise_crore(None) is None


def _drift_filing(symbol, numbers, session="2026-11-05", at="2026-11-05 11:00", event="results"):
    seen = pd.Timestamp(at, tz="Asia/Kolkata")
    return dict(symbol=symbol, session=session, seen=seen, event_type=event, numbers_json=numbers)


def test_drift_candidates_apply_the_cutoff_and_the_start_date():
    filings = pd.DataFrame(
        [
            _drift_filing("BIG", _numbers(200, 100)),  # 100 crore on 10,000: 1%
            _drift_filing("SMALL", _numbers(200, 100)),  # 100 crore on 20,000: 0.5%
            _drift_filing("OLD", _numbers(200, 100), session="2026-11-04"),
            _drift_filing("NEWS", _numbers(200, 100), event="order_win"),
            _drift_filing("NOCAP", _numbers(200, 100)),
        ]
    )
    caps = {"BIG|2026-11-05": 10000, "SMALL|2026-11-05": 20000, "OLD|2026-11-04": 10000, "NEWS|2026-11-05": 10000}
    assert list(drift_candidates(filings, caps)["symbol"]) == ["BIG"]


def _daily(symbol, prices):
    days = pd.bdate_range("2026-11-05", periods=len(prices))
    return [
        dict(symbol=symbol, day=d.date().isoformat(), t=d.tz_localize("Asia/Kolkata") + pd.Timedelta(hours=10), open=o, close=c)
        for d, (o, c) in zip(days, prices)
    ]


def test_drift_enters_after_the_reaction_session_and_holds_sixty():
    prices = [(90, 90)] + [(100, 100)] * (DRIFT_HOLD - 1) + [(100, 110)] + [(110, 110)] * 3
    flat = [(100, 100)] * len(prices)
    bars = pd.DataFrame(_daily("AAA", prices) + _daily("M1", flat) + _daily("M2", flat))
    done, running = drift_trades(pd.DataFrame([_drift_filing("AAA", None)]), bars, "2027-12-31", 1.0)
    assert running == 0 and len(done) == 1
    assert done.iloc[0]["gross"] == pytest.approx(10.0)
    assert done.iloc[0]["net"] == pytest.approx(9.0)
    assert done.iloc[0]["excess"] == pytest.approx(9.0)


def test_drift_counts_a_young_trade_as_running_and_drops_a_split():
    young = pd.DataFrame(_daily("AAA", [(100, 100)] * 10))
    done, running = drift_trades(pd.DataFrame([_drift_filing("AAA", None)]), young, "2027-12-31", 1.0)
    assert done.empty and running == 1
    split = [(100, 100)] * 20 + [(50, 50)] * (DRIFT_HOLD + 5)
    bars = pd.DataFrame(_daily("AAA", split))
    done, running = drift_trades(pd.DataFrame([_drift_filing("AAA", None)]), bars, "2027-12-31", 1.0)
    assert done.empty and running == 0


def test_a_filing_seen_after_the_close_reacts_next_session():
    prices = [(50, 50), (90, 90)] + [(100, 100)] * (DRIFT_HOLD - 1) + [(100, 120)] + [(120, 120)] * 2
    bars = pd.DataFrame(_daily("AAA", prices))
    filing = _drift_filing("AAA", None, at="2026-11-05 18:00")
    done, _ = drift_trades(pd.DataFrame([filing]), bars, "2027-12-31", 1.0)
    assert done.iloc[0]["gross"] == pytest.approx(20.0)


def test_drift_verdict_gate():
    good = Stats(120, 25, 2.0, 0.6, 3.0, 1.0, 1.0)
    assert drift_verdict(good, good, 0).startswith("PASS")
    assert "99 of 100" in drift_verdict(Stats(99, 25, 2.0, 0.6, 3.0, 1.0, 1.0), good, 7)
    assert drift_verdict(Stats(120, 19, 2.0, 0.6, 3.0, 1.0, 1.0), good, 0).startswith("RUNNING")
    assert drift_verdict(good, Stats(120, 25, 2.0, 0.6, 2.5, 1.0, 1.0), 0).startswith("FAIL")
    assert drift_verdict(Stats(120, 25, -1.0, 0.6, 3.0, 1.0, 1.0), good, 0).startswith("FAIL")


def _gap_bars(symbol="AAA", open_=103.0, later_low=103.0, last=106.0):
    """A finished session on 2026-11-04 closing at 100, then 2026-11-05 opening at `open_` with a 09:15-09:30 range of 102.5-104 and
    a 09:30 bar closing above it."""
    rows = [
        dict(symbol=symbol, day="2026-11-04", t=pd.Timestamp("2026-11-04 15:25", tz=IST), open=100, high=100, low=100, close=100)
    ]
    day = [("09:15", open_, 104, 102.5, 103.5), ("09:20", 103.5, 104, 103, 103.8), ("09:25", 103.8, 104, 103, 103.9)]
    day += [("09:30", 103.9, 104.6, 103.8, 104.5), ("10:00", 104.5, 105, later_low, 104.8), ("15:10", 105, 106, 104.9, last)]
    for hm, o, h, low, c in day:
        rows.append(
            dict(symbol=symbol, day="2026-11-05", t=pd.Timestamp(f"2026-11-05 {hm}", tz=IST), open=o, high=h, low=low, close=c)
        )
    return pd.DataFrame(rows)


def _results(at, kind="results", symbol="AAA"):
    return pd.DataFrame([dict(symbol=symbol, seen=pd.Timestamp(at, tz=IST), event_type=kind)])


def test_results_gap_takes_the_live_gap_rule_after_results_known_before_the_open():
    done = results_gap_trades(_results("2026-11-04 16:00"), _gap_bars(), "2026-11-06")
    assert len(done) == 1 and done.iloc[0]["day"] == "2026-11-05"
    assert done.iloc[0]["net"] == pytest.approx((106 / 104.5 - 1) * 100 - COST_PCT)
    assert done.iloc[0]["net_2x"] == pytest.approx((106 / 104.5 - 1) * 100 - COST_2X_PCT)


def test_results_gap_stops_at_the_range_low():
    done = results_gap_trades(_results("2026-11-04 16:00"), _gap_bars(later_low=102.0), "2026-11-06")
    assert done.iloc[0]["net"] == pytest.approx((102.5 / 104.5 - 1) * 100 - COST_PCT)


def test_results_gap_needs_results_known_before_the_bell_a_gap_and_a_finished_session():
    bars = _gap_bars()
    assert results_gap_trades(_results("2026-11-05 10:00"), bars, "2026-11-06").empty  # seen after the open
    assert results_gap_trades(_results("2026-11-03 16:00"), bars, "2026-11-06").empty  # before the previous session
    assert results_gap_trades(_results("2026-11-04 16:00", kind="order_win"), bars, "2026-11-06").empty
    assert results_gap_trades(_results("2026-11-04 16:00"), _gap_bars(open_=101.0), "2026-11-06").empty  # a 1% gap
    assert results_gap_trades(_results("2026-11-04 16:00"), bars, "2026-11-05").empty  # the session has not finished


def test_results_gap_verdict_gate():
    good = Stats(120, 35, 0.5, 0.6, 3.0, 0.4, 0.6)
    assert results_gap_verdict(good, good).startswith("PASS")
    assert results_gap_verdict(Stats(90, 35, 0.5, 0.6, 3.0, 0.4, 0.6), good).startswith("RUNNING")
    assert results_gap_verdict(Stats(120, 35, 0.5, 0.6, 3.0, -0.1, 0.6), good).startswith("FAIL")
    assert results_gap_verdict(good, Stats(120, 35, -0.1, 0.6, 3.0, 0.4, 0.6)).startswith("FAIL")


def v8(symbol, day, blocked=False, good=False, tier="filings", version="swing-v8", source="screener"):
    details = {"tier": tier, "evidence_json": []}
    if blocked:
        details["block_category"] = "fraud_governance"
    if good:
        details["good_news_ids"] = ["F1"]
    return dict(symbol=symbol, bar_date=day, candidate_source=source, strategy_version=version,
                signals_json=json.dumps({"technical": {"details": details}}))  # fmt: skip


def test_the_filings_check_is_judged_against_the_same_days_bought_rule_buys():
    from src.research.shadow import block_verdict, filings_cells, news_rank_verdict

    decisions = pd.DataFrame(
        [v8("A", "2026-12-10", blocked=True), v8("B", "2026-12-10"), v8("C", "2026-12-10", good=True),
         v8("D", "2026-12-10", version="swing-v7"), v8("E", "2026-12-10", source="held"),
         {**v8("F", "2026-12-10", tier="rule"), "signals_json": json.dumps({"technical": {"details": {"tier": "rule"}}})}]
    )  # fmt: skip
    outcomes = pd.DataFrame(
        {"symbol": list("ABCDEF"), "bar_date": ["2026-12-10"] * 6, "gross_return": [-0.05, 0.02, 0.08, 0, 0, 0]}
    )
    cells = filings_cells(decisions, outcomes)
    assert sorted(cells["symbol"]) == ["A", "B", "C"]  # swing-v7, a held stock and a rule HOLD are not rule BUYs of swing-v8
    a = cells.set_index("symbol")
    assert a.loc["A", "block_excess"] == pytest.approx(-0.05 - 0.05)  # against the bought B and C's mean
    assert a.loc["C", "news_excess"] == pytest.approx(0.08 - 0.02)  # against B, bought without good news
    assert block_verdict(cells) == "RUNNING (1 of 40 blocks)"
    assert news_rank_verdict(cells).startswith("RUNNING (1 of 100")


def test_forty_blocks_that_trailed_by_more_than_two_percent_pass():
    from src.research.shadow import block_verdict, filings_cells

    rows, outs = [], []
    for i in range(40):
        day = f"2026-12-{10 + i % 20:02d}" if i < 20 else f"2027-01-{1 + i % 20:02d}"
        rows += [v8(f"X{i}", day, blocked=True), v8(f"Y{i}", day)]
        outs += [(f"X{i}", day, -0.02 - 0.001 * (i % 3)), (f"Y{i}", day, 0.03)]
    cells = filings_cells(pd.DataFrame(rows), pd.DataFrame(outs, columns=["symbol", "bar_date", "gross_return"]))
    assert block_verdict(cells).startswith("PASS")
