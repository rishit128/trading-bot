"""Predefined 15% annual risk target, no leverage. Compare prior VIX,
20-session realized market volatility and equal-weight picked-stock volatility.
Use the stress entry and 5% next-open basket exit. Reject if either period
or universe trails baseline net, worsens drawdown, loses at doubled costs,
or loses without the best basket at ordinary costs. Previously seen samples.
"""

import json
import sqlite3
from unittest.mock import patch

import numpy as np
import pandas as pd
from research_rebound_protection import ROOT, load_panels, protection, rebound_signal, replay


def ticket(vol):
    if not np.isfinite(vol) or vol <= 0:
        return 0
    return 5000 * min(1, 0.15 / vol)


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
    guard = protection("loss", market, close / opens * raw)
    returns = close.pct_change(fill_method=None)
    realized = returns.NIFTYBEES.rolling(20).std() * np.sqrt(252)

    def basket(i, pairs):
        r = returns.iloc[i - 19 : i + 1][[s for s, _ in pairs]].mean(axis=1, skipna=False)
        return ticket(r.std(skipna=False) * np.sqrt(252))

    sizes = {
        "fixed": 5000,
        "vix": lambda i, p: ticket(vix.iloc[i - 1] / 100),
        "market": lambda i, p: ticket(realized.iloc[i]),
        "basket": basket,
    }
    print("Through", end, "universe sizing start cost baskets wins net ex_best dd_pct skipped")
    for label, mapping in [("all", sectors), ("archive", {s: v for s, v in sectors.items() if s in archived})]:
        for original in (True, False):
            mask = rebound_signal.market_events(market) if original else rebound & stress
            with patch.object(rebound_signal, "market_events", return_value=mask):
                picks = rebound_signal.select_baskets(raw, close, turnover, mapping, "2018-01-01")
            for name, size in ({"original": 5000} if original else sizes).items():
                for start, stop in [("2018-01-01", pd.Timestamp("2023-12-31")), ("2024-01-01", end)]:
                    for cost in (1, 2):
                        result = replay(
                            raw,
                            opens,
                            close,
                            picks,
                            pd.Timestamp(start),
                            stop,
                            cost,
                            ticket=size,
                            protection=None if original else guard,
                        )
                        print(label, name, start, cost, *result, flush=True)


if __name__ == "__main__":
    main()
