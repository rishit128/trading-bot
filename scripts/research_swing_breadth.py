"""Stocks-only swing test. Run with venv/bin/python scripts/research_swing_breadth.py.

Fixed hypotheses: every month-end, if fewer than half of the 200 most liquid
stocks are over their own 200-session average, hold at most three stocks
instead of five. Use the same 12-minus-1-month ranks, retention and 20% entry
budget per position in both portfolios. Fill at next open; idle cash earns
zero. The stock universe requires a known company sector.

A candidate must improve annualized return and Sharpe and limit drawdown
versus the five-stock control for both fresh starts, including 2x costs.
"""

import json

from research_swing_gradual import ROOT, load_panels, ranks, report, simulate


def main():
    raw_open, opens, close, turnover = load_panels()
    sectors = json.loads((ROOT / "research_cache" / "sectors.json").read_text())
    symbols = [symbol for symbol in close if sectors.get(symbol)]
    days = close.index
    monthly = close.groupby(days.to_period("M")).tail(1).index
    starts = ("2019-01-01", "2024-01-01")
    start_signals = [days[days.searchsorted(start) - 1] for start in starts]
    dates = monthly[monthly >= start_signals[0]].union(start_signals)
    mean = close[symbols].rolling(200).mean().loc[dates]
    liquidity = turnover[symbols].rolling(20).median().loc[dates]
    slot_limits = {}
    for date in dates:
        universe = liquidity.loc[date].where(mean.loc[date].notna()).dropna().nlargest(200).index
        assert len(universe) == 200
        breadth = close.loc[date, universe].gt(mean.loc[date, universe]).mean()
        slot_limits[date] = 3 if breadth < 0.50 else 5

    # Retain the ETF column only as a calendar sentinel expected by ranks().
    ranked = ranks(close[[*symbols, "NIFTYBEES"]], opens[[*symbols, "NIFTYBEES"]], turnover[[*symbols, "NIFTYBEES"]], dates)[
        "raw"
    ]
    print(
        f"{len(symbols)} stocks through {days[-1].date()}, reduced exposure at {sum(n == 3 for n in slot_limits.values())} of {len(dates)} reviews"
    )
    passed = []
    for start in starts:
        for costs in (1, 2):
            print(f"{start} {costs}x five slots  ", end="")
            base = report(simulate(raw_open, opens, close, start, ranked, costs))
            print(f"{start} {costs}x breadth     ", end="")
            variant = report(simulate(raw_open, opens, close, start, ranked, costs, slot_limits))
            passed.append(variant[0] > base[0] and variant[1] > base[1] and variant[2] >= base[2])
    print(f"Passed gate: {all(passed)}")


if __name__ == "__main__":
    main()
