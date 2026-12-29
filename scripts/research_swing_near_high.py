"""Test monthly 52-week-high proximity versus 12-minus-1-month momentum.

Rules fixed before running. Use the same positive-momentum, liquidity and
price-history eligibility for both ranks. Compare closing price as a fraction
of the last 252 closing highs to the original return ranking. Buy at the next
open. Compare five equal entry slots with ten; retain positions in the
top twice the slot count, and keep cash idle. No funds are purchased.

Run two fresh starts with Rs 50,000, and charge normal and doubled modeled
delivery fees and slippage. A candidate must exceed the monthly five-stock
momentum control's return and Sharpe and match or improve its drawdown at
both starts and costs. Compare paired five- and ten-stock rules to diagnose
the contribution of the signal and the position count.

Follow-up after the original run: for both five-stock rankings, widen
retention from rank ten to rank thirty. This tests turnover sensitivity.

Sources: George and Hwang 2004, DOI 10.1111/j.1540-6261.2004.00695.x;
Rajan Raju's India study, DOI 10.2139/ssrn.4587697.
"""

import argparse
import json

from research_swing_gradual import ETF, ROOT, load_panels, ranks, report, simulate

STARTS = ("2019-01-01", "2024-01-01")
VARIANTS = (("raw", 5), ("raw", 10), ("near_high", 5), ("near_high", 10))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wide-hold", action="store_true", help="Test the follow-up retention rule")
    parser.add_argument(
        "--retention-check", action="store_true", help="Compare neighboring retention ranks and nonoverlapping periods"
    )
    flags = parser.parse_args()
    wide_hold = flags.wide_hold
    raw_open, opens, close, turnover = load_panels()
    sectors = json.loads((ROOT / "research_cache" / "sectors.json").read_text())
    symbols = [symbol for symbol in close if sectors.get(symbol)]
    columns = [*symbols, ETF]
    days = close.index
    monthly = close.groupby(days.to_period("M")).tail(1).index
    start_signals = [days[days.searchsorted(start) - 1] for start in STARTS]
    dates = monthly[monthly >= start_signals[0]].union(start_signals)
    choices = ranks(close[columns], opens[columns], turnover[columns], dates, include_high=True)
    print(f"{len(symbols)} sector-mapped companies through {days[-1].date()}", flush=True)
    variants = [(name, slots, 2) for name, slots in VARIANTS]
    if wide_hold:
        variants = [("raw", 5, 2), ("raw", 5, 6), ("near_high", 5, 6)]
    windows = [(start, None) for start in STARTS]
    if flags.retention_check:
        variants = [("raw", 5, buffer) for buffer in (2, 4, 6, 8)]
        windows = [(STARTS[0], "2023-12-31"), (STARTS[1], None)]
    scores = {}
    for start, end in windows:
        panels = [frame.loc[:end] for frame in (raw_open, opens, close)]
        for costs in (1, 2):
            for name, slots, buffer in variants:
                print(
                    f"{start}:{end or days[-1].date()}  {costs}x  {name:9s}/{slots:<2d} keep {slots * buffer:2d}",
                    end="  ",
                    flush=True,
                )
                result = simulate(*panels, start, choices[name], costs, portfolio_slots=slots, retention_multiple=buffer)
                scores[start, costs, name, slots, buffer] = report(result)

    for name, slots, buffer in variants[1:]:
        comparisons = [
            (scores[start, costs, name, slots, buffer], scores[start, costs, "raw", 5, 2]) for start in STARTS for costs in (1, 2)
        ]
        passed = all(c[0] > b[0] and c[1] > b[1] and c[2] >= b[2] for c, b in comparisons)
        print(f"{name}/{slots} keep {slots * buffer} passed gate: {passed}")


if __name__ == "__main__":
    main()
