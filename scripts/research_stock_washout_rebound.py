"""Fixed exploratory NSE stock-only pilot. No overlapping baskets per horizon.
Signal: NIFTYBEES was down >=5% over five sessions as of yesterday and closes
up >=1% today. Use five liquid stocks that lost the most in yesterday's
five-session selloff and also rebounded today. One per sector. Compare to
liquid same-sector rebounders closest to flat during that selloff.
Next open entry and fixed 10 or 20-session open exit. Cash otherwise.

Run with --paper for a read-only forward trial using cached NIFTYBEES
daily closes and complete stock sessions archived in intraday.db. Each
run reproduces the virtual entries and exits from the activation date.
The report uses Rs 25,000 across up to five positions and the 20-session exit.
"""

import argparse
import json
import sqlite3

import numpy as np
import pandas as pd
from research_swing_gradual import ROOT, load_panels

from src.engine.costs import SLIPPAGE, india_delivery_fees
from src.engine.rebound_signal import market_events, select_baskets

ACTIVATION = "2026-12-24"
HORIZON = 20
TICKET = 5000


def forward_panels(benchmark, sectors):
    with sqlite3.connect((ROOT / "intraday.db").as_uri() + "?mode=ro", uri=True) as conn:
        archive = pd.read_sql_query(
            "SELECT day, symbol, ts, open, close, volume FROM intraday_bars WHERE day >= ? ORDER BY ts",
            conn,
            params=((pd.Timestamp(ACTIVATION) - pd.Timedelta(days=40)).strftime("%Y-%m-%d"),),
            parse_dates=["day", "ts"],
        )
    archive = archive[archive.symbol.isin(sectors)]
    grouped = archive.groupby(["day", "symbol"])
    daily = grouped.agg(
        open=("open", "first"),
        close=("close", "last"),
        volume=("volume", "sum"),
        first=("ts", "first"),
        last=("ts", "last"),
        count=("ts", "size"),
    )
    full = daily[
        (daily["first"].dt.strftime("%H:%M") == "03:45") & (daily["last"].dt.strftime("%H:%M") == "09:55") & daily["count"].eq(75)
    ]
    # Entry and exit markets can be observed as soon as the opening bar is archived.
    raw = daily[daily["first"].dt.strftime("%H:%M") == "03:45"]["open"].unstack()
    close = full["close"].unstack().reindex(benchmark.index)
    turnover = (full["close"] * full["volume"]).unstack().reindex_like(close)
    close["NIFTYBEES"] = benchmark
    return raw.reindex_like(close), close, turnover


def paper(benchmark, sectors):
    recent = benchmark.loc[ACTIVATION:]
    latest = benchmark.index[-1]
    print(
        f"Benchmark through {latest.date()}, prior five-session return "
        f"{benchmark.pct_change(5).shift().iloc[-1]:+.2%}, last session {benchmark.pct_change().iloc[-1]:+.2%}"
    )
    if recent.empty:
        print(f"Paper trial starts {ACTIVATION}. Waiting for the first completed benchmark session.")
        return
    if not market_events(benchmark).loc[ACTIVATION:].any():
        print("No qualifying market rebound. Virtual cash Rs 25,000.")
        return
    raw, close, turnover = forward_panels(benchmark, sectors)
    days = close.index
    resume, realized = 0, 0.0
    baskets = select_baskets(raw, close, turnover, sectors, ACTIVATION)
    for i, pairs in baskets.items():
        entry = i + 1
        if entry < resume:
            continue
        if entry >= len(days):
            print(f"{days[i].date()} signal, pending next opening prices: {pairs}")
            break
        buys = []
        for symbol, _ in pairs:
            buy = raw.at[days[entry], symbol] * (1 + SLIPPAGE)
            if pd.isna(buy) or buy <= 0:
                print(f"{days[entry].date()} {symbol} opening price missing; skipped")
                continue
            qty = int(TICKET / (buy + india_delivery_fees("BUY", buy)))
            if qty:
                buys.append((symbol, qty, buy))
        print(f"{days[entry].date()} virtual entries (symbol, shares, fill): {buys}")
        if not buys:
            continue
        exit_bar = entry + HORIZON
        resume = exit_bar + 1
        if exit_bar >= len(days):
            print(f"Open basket, {exit_bar - len(days) + 1} sessions to the planned exit.")
            break
        missing = False
        for symbol, qty, buy in buys:
            sell = raw.at[days[exit_bar], symbol] * (1 - SLIPPAGE)
            if pd.isna(sell) or not 0.5 < sell / buy < 1.8:
                print(f"{symbol} exit needs review for missing price or corporate action.")
                missing = True
                continue
            purchase, proceeds = qty * buy, qty * sell
            realized += proceeds - purchase - india_delivery_fees("BUY", purchase) - india_delivery_fees("SELL", proceeds)
        if missing:
            break
        print(f"{days[exit_bar].date()} basket exit, cumulative realized P&L Rs {realized:,.2f}")
    if not baskets:
        print("No basket could be formed from the eligible archived stocks. Virtual cash Rs 25,000.")


def simulate(raw, opens, days, picks, start, end, horizon, cost):
    slip = cost * SLIPPAGE
    last_exit, rows, missing = -1, [], 0
    for i, pairs in picks.items():
        x = i + 1 + horizon
        if i + 1 <= last_exit or x >= len(days) or not pd.Timestamp(start) <= days[i + 1] <= days[x] <= pd.Timestamp(end):
            continue
        outcomes = []
        for pair in pairs:
            trade = []
            for s in pair:
                actual, adjusted, finish = raw.at[days[i + 1], s], opens.at[days[i + 1], s], opens.at[days[x], s]
                if not np.isfinite([actual, adjusted, finish]).all() or not 0.5 < finish / adjusted < 1.8:
                    break
                buy = actual * (1 + slip)
                sell = finish / adjusted * actual * (1 - slip)
                qty = int(5000 / (buy + cost * india_delivery_fees("BUY", buy)))
                proceeds, principal = qty * sell, qty * buy
                if not qty:
                    break
                fees = cost * (india_delivery_fees("BUY", principal) + india_delivery_fees("SELL", proceeds))
                trade.append(proceeds - principal - fees)
            if len(trade) == 2:
                outcomes.append(trade)
            else:
                missing += 1
        if outcomes:
            p, b = np.sum(outcomes, axis=0)
            rows.append((str(days[i + 1].date()), len(outcomes), p, b))
        last_exit = x
    print(
        start,
        end,
        horizon,
        cost,
        "baskets",
        len(rows),
        "pairs",
        sum(r[1] for r in rows),
        "missing",
        missing,
        "stock pnl",
        round(sum(r[2] for r in rows)),
        "control pnl",
        round(sum(r[3] for r in rows)),
        "basket wins",
        sum(r[2] > r[3] for r in rows),
        "dates",
        [r[0] for r in rows],
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--paper", action="store_true", help="Replay only the forward paper trial on saved bars")
    args = parser.parse_args()
    sectors = json.loads((ROOT / "research_cache/sectors.json").read_text())
    if args.paper:
        benchmark = pd.read_pickle(ROOT / "research_cache/angel_daily_etf/NIFTYBEES.pkl").Close.sort_index()
        paper(benchmark, sectors)
        return
    raw, opens, close, turnover = load_panels()
    picks = select_baskets(raw, close, turnover, sectors, "2018-01-01")
    print(f"{len(picks)} market events with eligible pairs")
    for start, end in [("2018-01-01", "2023-12-31"), ("2024-01-01", "2026-11-11")]:
        for horizon in (10, 20):
            for cost in (0, 1, 2):
                simulate(raw, opens, close.index, picks, start, end, horizon, cost)


if __name__ == "__main__":
    main()
