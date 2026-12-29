"""Market Rebound risk test. Research only.

Keep the existing maximum hold and stock selector. After a close below the
pre-rebound five-session market low or a 5% basket loss (separate trials),
exit next open. No same-close fills. Allow fresh signals after exit.
Compare full history with today's archive membership as a sensitivity test.
Both universes have survivorship bias. Reject if either period trails original,
has worse drawdown, loses at double costs or relies on one winning basket.
"""

import json
import sqlite3
from unittest.mock import patch

import numpy as np
import pandas as pd
from research_rebound_frequency import ROOT, load_panels, rebound_signal, replay


def protection(rule, market, marks):
    def exit_day(i, fills, planned):
        if rule == "low":
            broken = market.iloc[i + 1 : planned] < market.iloc[i - 5 : i].min()
        elif rule == "loss":
            principal = sum(q * buy for _, q, buy in fills)
            value = sum(q * marks[s].iloc[i + 1 : planned].ffill().fillna(buy) for s, q, buy in fills)
            broken = value <= 0.95 * principal
        else:
            raise ValueError(rule)
        hits = np.flatnonzero(broken)
        return i + 2 + int(hits[0]) if len(hits) else planned

    return exit_day


def main():
    raw, opens, close, turnover = load_panels()
    sectors = json.loads((ROOT / "research_cache/sectors.json").read_text())
    with sqlite3.connect((ROOT / "intraday.db").as_uri() + "?mode=ro", uri=True) as conn:
        archived = {r[0] for r in conn.execute("SELECT DISTINCT symbol FROM intraday_bars WHERE day='2026-12-28'")}
    market = close.NIFTYBEES
    vix = pd.read_pickle(ROOT / "research_cache/index_INDIAVIX_10y.pkl").reindex(close.index)
    stress = vix.shift() >= vix.shift(2).rolling(252, min_periods=240).quantile(0.75)
    rebound = market.pct_change(5, fill_method=None).shift().le(-0.03) & market.pct_change(fill_method=None).ge(0.01)
    end = min(vix.last_valid_index(), close.index[-1])
    marks = close / opens * raw
    print("through", end, "universe signal exit start ticket cost baskets wins net ex_best dd_pct skipped")
    for universe, mapping in [("all", sectors), ("archive", {s: v for s, v in sectors.items() if s in archived})]:
        for name, mask in [("original", rebound_signal.market_events(market)), ("stress", rebound & stress)]:
            with patch.object(rebound_signal, "market_events", return_value=mask):
                picks = rebound_signal.select_baskets(raw, close, turnover, mapping, "2018-01-01")
            for rule in ("time", "low", "loss"):
                guard = None if rule == "time" else protection(rule, market, marks)
                for start, stop in [("2018-01-01", pd.Timestamp("2023-12-31")), ("2024-01-01", end)]:
                    for ticket, cost in [(5000, 1), (5000, 2), (2500, 1), (2500, 2)]:
                        print(
                            universe,
                            name,
                            rule,
                            start,
                            ticket,
                            cost,
                            *replay(raw, opens, close, picks, pd.Timestamp(start), stop, cost, ticket=ticket, protection=guard),
                            flush=True,
                        )


if __name__ == "__main__":
    main()
