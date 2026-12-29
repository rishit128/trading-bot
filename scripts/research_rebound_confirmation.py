"""Research only. Compare immediate, delayed and confirmed entry.

Freeze signal-day selections. For confirmation require a higher NIFTYBEES
close the following session, then enter at the subsequent open. Delay alone
controls for skipping the first opening price. Compare beaten-down names with
the scanner's closest-to-flat peers in the same sectors. Maintain the 5%
basket stop and 20-session time exit from entry. Both windows previously seen.
Also test the 500 most liquid names on each signal date using only trailing
turnover. Current sector mappings and cached symbols retain survivorship bias.
Require no worse net or drawdown vs current in both windows and universes,
positive doubled-cost net and positive normal net without best basket.
"""

import json
import sqlite3
from unittest.mock import patch

import pandas as pd
from research_rebound_protection import ROOT, load_panels, protection, rebound_signal, replay


def timed(picks, market, rule):
    if rule == "immediate":
        return picks
    if rule not in ("delay", "confirm"):
        raise ValueError(rule)
    return {
        i + 1: pairs
        for i, pairs in picks.items()
        if i + 1 < len(market) and (rule == "delay" or market.iloc[i + 1] > market.iloc[i])
    }


def stronger(picks, close):
    """After confirmation choose the stronger one-day return within each original pair."""
    selected = {}
    for i, pairs in picks.items():
        choices = []
        for a, b in pairs:
            ra, rb = close.iloc[i][[a, b]] / close.iloc[i - 1][[a, b]] - 1
            if pd.notna(ra) and pd.notna(rb):
                choices.append((a, b) if ra > rb else (b, a))
        if len(choices) >= 3:
            selected[i] = choices
    return selected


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
    print("Through", end, "universe rule start cost baskets wins net ex_best dd_pct skipped")
    events = rebound_signal.market_events(market) | (rebound & stress)
    mapped = [s for s in close if sectors.get(s)]
    liquidity = turnover[mapped].rolling(20).median().loc[events]
    screened = raw.copy()
    # Only change eligibility at signal time, never the execution prices.
    screened.loc[events, mapped] = raw.loc[events, mapped].where(liquidity.rank(axis=1, method="first", ascending=False) <= 500)
    for label, mapping, prices in [
        ("liquid500", sectors, screened),
        ("all", sectors, raw),
        ("archive", {s: v for s, v in sectors.items() if s in archived}, raw),
    ]:
        baseline = rebound_signal.select_baskets(prices, close, turnover, mapping, "2018-01-01")
        with patch.object(rebound_signal, "market_events", return_value=rebound & stress):
            picks = rebound_signal.select_baskets(prices, close, turnover, mapping, "2018-01-01")
        trials = {"current": (baseline, 0, None)}
        for timing in ("immediate", "delay", "confirm"):
            for leg, selection in enumerate(("losers", "peers")):
                trials[timing + "_" + selection] = (timed(picks, market, timing), leg, guard)
        trials["confirm_stronger"] = (stronger(timed(picks, market, "confirm"), close), 0, guard)
        for start, stop in [("2018-01-01", pd.Timestamp("2023-12-31")), ("2024-01-01", end)]:
            for name, (signals, leg, exit_rule) in trials.items():
                for cost in (1, 2):
                    stats = replay(raw, opens, close, signals, pd.Timestamp(start), stop, cost, leg=leg, protection=exit_rule)
                    print(label, name, start, cost, *stats, flush=True)


if __name__ == "__main__":
    main()
