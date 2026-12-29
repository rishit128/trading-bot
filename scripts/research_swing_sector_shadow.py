"""Record-only paired sector rank using observed swing-v8 scanner decisions.

Select the first stored scan on each signal date, and only use standard
scanner BUYs. Rank that common candidate set by momentum and the fixed 25%
sector blend. Price the top picks at the same five-minute open strictly after
the last decision in the batch. Measure returns after delivery fees at five
or twenty sessions. A missing bar leaves that pair pending or unavailable.
Default observations start after the retrospective study. SQLite is read-only.
"""

import argparse
import json
import sqlite3
from datetime import date, timedelta

import pandas as pd
from research_short_term import load
from research_swing_paper_audit import ROOT, TICKET, trade_net
from research_swing_signal_rank import rank_variants

from src.app.wiring import screen_config
from src.config import load_settings
from src.data.universe import Candidate

QUERY = """
SELECT bar_date, created_at, symbol, candidate_source, rule_action, final_action, snapshot_json
FROM decisions
WHERE strategy_version = 'swing-v8' AND bar_date BETWEEN ? AND ?
ORDER BY created_at, id
"""


def read_decisions(start, end, sectors):
    uri = (ROOT / "trading.db").as_uri() + "?mode=ro"
    with sqlite3.connect(uri, uri=True) as conn:
        frame = pd.read_sql_query(QUERY, conn, params=(start, end), parse_dates=["bar_date", "created_at"])
    if frame.empty:
        return {}, {}
    ranked, timestamps = {}, {}
    for day, rows in frame.groupby("bar_date"):
        # Stored rows of one cycle are normally milliseconds apart. The next
        # scheduled cycle is about 30 minutes later.
        first = rows.created_at.iloc[0]
        batch = rows[rows.created_at <= first + pd.Timedelta(minutes=3)]
        picks = batch[
            batch.candidate_source.str.startswith("screener", na=False)
            & batch.rule_action.eq("BUY")
            & batch.final_action.eq("BUY")
        ].drop_duplicates("symbol")
        candidates = []
        for row in picks.itertuples():
            if row.symbol not in sectors:
                continue
            payload = json.loads(row.snapshot_json or "{}")
            momentum, price = payload.get("momentum_12_1"), payload.get("price")
            if momentum is None or price is None or not 0 < price <= TICKET:
                continue
            candidates.append(Candidate(row.symbol, price, 0, 0, 0, 1, momentum))
        if len(candidates) >= 3:
            ranked[day] = sorted(candidates, key=lambda c: c.score, reverse=True)
            timestamps[day] = batch.created_at.max()
    return ranked, timestamps


def daily_data(conn, start, first_scan, end, sectors):
    cache = load()
    benchmark = pd.read_pickle(ROOT / "research_cache" / "angel_daily" / "NIFTYBEES.pkl")
    archive_start = max(start, min(first_scan, benchmark.index.max() + pd.Timedelta(days=1)))
    archive = pd.read_sql_query(
        """SELECT symbol, day, ts, close, volume FROM intraday_bars
           WHERE day BETWEEN ? AND ? AND close > 0 ORDER BY ts""",
        conn,
        params=(archive_start.strftime("%Y-%m-%d"), end),
        parse_dates=["day", "ts"],
    )
    if not archive.empty:
        daily = archive.groupby(["symbol", "day"]).agg(
            Close=("close", "last"), Volume=("volume", "sum"), first=("ts", "first"), last=("ts", "last")
        )
        daily = daily[(daily["first"].dt.strftime("%H:%M") == "03:45") & (daily["last"].dt.strftime("%H:%M") == "09:55")]
    else:
        daily = pd.DataFrame(columns=["Close", "Volume"], index=pd.MultiIndex.from_arrays([[], []]))
    additions = {s: f.droplevel(0)[["Close", "Volume"]] for s, f in daily.groupby(level=0)}
    bars = {}
    for symbol in sectors.keys() & cache.keys():
        original = cache[symbol][["Close", "Volume"]].loc[start:]
        extra = additions.get(symbol)
        bars[symbol] = pd.concat([original, extra.loc[~extra.index.isin(original.index)]]) if extra is not None else original
    days = benchmark.index.union(pd.DatetimeIndex(daily.index.get_level_values(1).unique())).sort_values()
    return bars, days, daily


def outcomes(conn, daily, days, timestamp, pair, horizon):
    # Floor plus one ensures an order cannot execute at the timestamp of the decision.
    fill_at = timestamp.floor("5min") + pd.Timedelta(minutes=5)
    entry_day = fill_at.normalize()
    if entry_day not in days:
        return None
    end_pos = days.get_loc(entry_day) + horizon - 1
    if end_pos >= len(days):
        return None
    exit_day = days[end_pos]
    result = []
    for symbol in pair:
        quote = conn.execute(
            "SELECT open FROM intraday_bars WHERE symbol=? AND ts=? AND open>0",
            (symbol, fill_at.strftime("%Y-%m-%d %H:%M:%S.%f")),
        ).fetchone()
        if quote is None or (symbol, exit_day) not in daily.index:
            return None
        net = trade_net(pd.Series({"entry_price": quote[0], "exit_price": daily.at[(symbol, exit_day), "Close"]}))
        if pd.isna(net):
            return None
        result.append(net)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--from-date", type=date.fromisoformat, default=date(2026, 12, 24))
    parser.add_argument("--through-date", type=date.fromisoformat, default=date.max)
    parser.add_argument("--horizon", type=int, choices=(5, 20), default=20)
    args = parser.parse_args()
    sectors = json.loads((ROOT / "research_cache" / "sectors.json").read_text())
    baseline, timestamps = read_decisions(args.from_date.isoformat(), args.through_date.isoformat(), sectors)
    if not baseline:
        print("No eligible observed scans in this period.")
        return
    uri = (ROOT / "intraday.db").as_uri() + "?mode=ro"
    with sqlite3.connect(uri, uri=True) as conn:
        bars, days, daily = daily_data(
            conn, min(baseline) - timedelta(days=140), min(baseline), args.through_date.isoformat(), sectors
        )
        filtered = {d: [c for c in candidates if c.symbol in bars] for d, candidates in baseline.items() if d in days}
        filtered = {d: candidates for d, candidates in filtered.items() if len(candidates) >= 3}
        variant = rank_variants(bars, days, filtered, sectors, screen_config(load_settings()).min_traded_value)["sector25"]
        rows = []
        for day, ordinary in filtered.items():
            pair = (ordinary[0].symbol, variant[day][0].symbol)
            result = outcomes(conn, daily, days, timestamps[day], pair, args.horizon)
            rows.append((day.date(), *pair, *(result or [None, None])))
    if not rows:
        print("No scans have three mapped candidates and a matching market date.")
        return
    result = pd.DataFrame(rows, columns=["date", "momentum", "sector25", "momentum_net", "sector25_net"])
    result["changed"] = result.momentum.ne(result.sector25)
    result["edge"] = result.sector25_net - result.momentum_net
    print(result.to_string(index=False, float_format=lambda value: f"{value:+.2%}"))
    complete = result.dropna(subset=["edge"])
    changed = complete[complete.changed]
    print(
        f"Scans {len(result)}, changed picks {result.changed.sum()}, complete pairs {len(complete)}, "
        f"complete changed pairs {len(changed)}"
    )
    if not complete.empty:
        print(f"Mean net edge per scan {complete.edge.mean():+.2%}")
    if not changed.empty:
        print(f"Mean net edge when picks differ {changed.edge.mean():+.2%}, wins {changed.edge.gt(0).sum()}/{len(changed)}")


if __name__ == "__main__":
    main()
