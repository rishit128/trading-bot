"""Research only. Keep Market Rebound stock selection and 20-session hold fixed.

Compare the original trigger with a 3% drop and with a 3% drop conditional
on prior India VIX in the top quarter of the preceding year's readings.
The latter tests the stress hypothesis in Nagel, NBER w17653, in Indian stocks.
Use the same observed dates for all, restart in 2024, and stress costs.
Reject if either period loses after doubled costs, depends on its best
basket, or trails the original net. Historical dates have been seen before.
"""

import json
from unittest.mock import patch

import numpy as np
import pandas as pd
from research_swing_gradual import ROOT, load_panels

from src.engine import rebound_signal
from src.engine.costs import SLIPPAGE, india_delivery_fees


def replay(raw, opens, close, picks, start, end, cost, leg=0, ticket=5000, detail=False, protection=None):
    days = close.index
    equity = 25000.0
    curve, results, skipped = [equity], [], 0
    last = -1
    for i, pairs in picks.items():
        entry, exit_day = i + 1, i + 21
        if entry <= last or exit_day >= len(days) or not start <= days[entry] <= days[exit_day] <= end:
            continue
        budget = ticket(i, pairs) if callable(ticket) else ticket
        cash = equity
        sales = 0.0
        fills = []
        for pair in pairs:
            symbol = pair[leg]
            price = raw.at[days[entry], symbol]
            if not np.isfinite(price) or price <= 0:
                skipped += 1
                continue
            buy = price * (1 + cost * SLIPPAGE)
            qty = int(min(cash, budget) / (buy + cost * india_delivery_fees("BUY", buy)))
            if not qty:
                skipped += 1
                continue
            cash -= qty * buy + cost * india_delivery_fees("BUY", qty * buy)
            fills.append((symbol, qty, buy))
        if not fills:
            continue
        if protection:
            exit_day = protection(i, fills, exit_day)
        final = exit_day
        exits = []
        for symbol, qty, buy in fills:
            x = exit_day
            while x < len(days) and days[x] <= end and not 0.5 < raw.at[days[x], symbol] / buy < 1.8:
                x += 1
            if x >= len(days) or days[x] > end:
                raise ValueError(("Unresolved paper exit", symbol, days[entry]))
            final = max(final, x)
            exits.append((symbol, qty, x, buy))
        marks = np.zeros(final - entry)
        for symbol, qty, x, buy in exits:
            sell = raw.at[days[x], symbol] * (1 - cost * SLIPPAGE)
            values = close[symbol].iloc[entry:x] / opens[symbol].iloc[entry:x] * raw[symbol].iloc[entry:x]
            marks[: x - entry] += qty * values.ffill().fillna(buy).to_numpy()
            proceeds = qty * sell - cost * india_delivery_fees("SELL", qty * sell)
            marks[x - entry :] += proceeds
            sales += proceeds
        if detail:
            print(
                "entry",
                days[entry].date(),
                "net",
                round(cash + sales - equity),
                "exits",
                [(s, str(days[x].date())) for s, _, x, _ in exits],
            )
        curve.extend(cash + marks)
        results.append((days[entry], cash + sales - equity))
        equity = cash + sales
        curve.append(equity)
        last = final
    pnl = np.array([v for _, v in results])
    dd = np.min(curve / np.maximum.accumulate(curve) - 1)
    return (
        len(results),
        int((pnl > 0).sum()),
        round(pnl.sum()),
        round(pnl.sum() - pnl.max(initial=0)),
        round(dd * 100, 2),
        skipped,
    )


def main():
    raw, opens, close, turnover = load_panels()
    sectors = json.loads((ROOT / "research_cache/sectors.json").read_text())
    vix = pd.read_pickle(ROOT / "research_cache/index_INDIAVIX_10y.pkl").reindex(close.index)
    stress = vix.shift() >= vix.shift(2).rolling(252, min_periods=240).quantile(0.75)
    market = close.NIFTYBEES
    mild = market.pct_change(5, fill_method=None).shift().le(-0.03) & market.pct_change(fill_method=None).ge(0.01)
    end = min(vix.last_valid_index(), close.index[-1])
    print("Through", end, "baskets wins net ex_best dd_pct skipped")
    for name, mask in [("original", rebound_signal.market_events(market)), ("mild", mild), ("stress", mild & stress)]:
        with patch.object(rebound_signal, "market_events", return_value=mask):
            picks = rebound_signal.select_baskets(raw, close, turnover, sectors, "2018-01-01")
        for start, stop in [("2018-01-01", pd.Timestamp("2023-12-31")), ("2024-01-01", end)]:
            for cost, leg, ticket in [(c, l, t) for l in (0, 1) for t in (5000, 2500) for c in (0, 1, 2)]:
                print(
                    name,
                    start,
                    cost,
                    "control" if leg else "stocks",
                    ticket,
                    *replay(
                        raw,
                        opens,
                        close,
                        picks,
                        pd.Timestamp(start),
                        stop,
                        cost,
                        leg,
                        ticket,
                        cost == 1 and ticket == 5000 and (name == "original" or name == "stress"),
                    ),
                    flush=True,
                )


if __name__ == "__main__":
    main()
