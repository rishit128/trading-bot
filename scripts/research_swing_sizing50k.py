"""Swing: how many stocks, and how big, now that the account is Rs 50,000 (declared 2026-12-09, before any result).

Why: the account grew from Rs 25,000 to Rs 50,000. Live sizing is 8.8% of the whole account a stock, at most 90% invested, and
the core sleeve keeps 25% in two index ETFs (NIFTYBEES 10%, MID150BEES 15%) that count against the 90%. So the stock part is
about 65% of the account, Rs 32,500, and each stock gets 8.8% / 65% = 13.5% of it: about 7 stocks of Rs 4,400. The last sizing
test (2026-10, Rs 25,000) found 15 x 8.8% best over the full period and 8 x 11% to 4 x 22% better over the last 3 to 5 years,
no variant better in all windows. A bigger account pays the flat Rs 23.60 depository charge on fewer, bigger sales, so the
answer can move: this test re-asks it at the new size.

Rule (fixed): the stock part alone, as its own account of Rs 32,500 (the ETF sleeve is held outside and is not changed), with
the live configuration on Angel One daily bars of every NSE stock (research_cache/angel_daily_all): scanner, 12-1 ranking, the
risk engine, the 15% stop, the 200-day exit, the +100% target, delivery fees, slippage, the AI stand-in 0.75. Only the number
of stocks and the share of the part each gets change, always filling about 97% (a 3% cash reserve, as the sleeve keeps):
  P4  4 x 24.2%   P5  5 x 19.4%   P6  6 x 16.2%   P7  7 x 13.5% (BASE: today's live sizing)
  P8  8 x 12.1%   P10 10 x 9.7%   P12 12 x 8.1%   P15 15 x 6.5%
A stock is a candidate only if one share costs at most its position (the live rule: affordable_pct = the position's share).

Gate (declared): a variant replaces the base only if, against P7, in EACH of the full period, the last 5 years and the last 3
years its Sharpe is at least 0.05 higher and its worst drawdown no more than 2 points deeper, both halves of the full period are
positive, and each neighbour in the list has a Sharpe at least the base's in all three windows. If several pass, the highest
last-3-years Sharpe is taken. Otherwise today's sizing stays. Survivorship: today's stock list, as in every earlier test.

    python scripts/research_swing_sizing50k.py"""

import dataclasses
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from research_short_term import load  # noqa: E402
from research_swing_exits import halves  # noqa: E402

from src.app.wiring import screen_config  # noqa: E402
from src.config import load_settings  # noqa: E402
from src.data.universe import MOMENTUM_BARS  # noqa: E402
from src.engine.costs import SLIPPAGE, india_delivery_fees  # noqa: E402
from src.research.backtest import Result, simulate  # noqa: E402
from src.research.live_backtest import DEFAULT_CONFIDENCE, LiveRun, make_buy_source, ranked_candidates, summarize_run  # noqa: E402

CAPITAL = 32_500.0  # the stock part of Rs 50,000: 90% invested less the 25% ETF sleeve
FILL = 0.97
VARIANTS = {"P4": 4, "P5": 5, "P6": 6, "P7": 7, "P8": 8, "P10": 10, "P12": 12, "P15": 15}
BASE = "P7"
ORDER = list(VARIANTS)


def size_of(n: int) -> float:
    return 0.135 if n == 7 else round(FILL / n, 3)


def main() -> None:
    logging.basicConfig(level=logging.WARNING)
    settings = load_settings()
    cfg = screen_config(settings)
    bars = load()
    close = pd.DataFrame({s: df["Close"] for s, df in bars.items()}).sort_index()
    volume = pd.DataFrame({s: df["Volume"] for s, df in bars.items()}).reindex(close.index)
    print(f"{len(bars)} NSE stocks (Angel One daily), {close.index[0].date()} .. {close.index[-1].date()}", flush=True)

    stats: dict = {}
    windows = {
        "full": close.index[MOMENTUM_BARS],
        "last 5y": close.index[-1] - pd.DateOffset(years=5),
        "last 3y": close.index[-1] - pd.DateOffset(years=3),
    }
    for window, start in windows.items():
        start = close.index[close.index.searchsorted(start)]
        dates = [d for d in close.index if d >= start]
        warm = close.index.searchsorted(start - pd.Timedelta(days=330))
        frames = {s: df.loc[close.index[warm] :] for s, df in bars.items()}
        ranked = ranked_candidates(close, volume, dates, cfg, None)
        print(f"\n=== {window}: {start.date()} .. {close.index[-1].date()} ===")
        print(
            f"{'sizing':12s}{'return':>9}{'CAGR':>8}{'Sharpe':>8}{'maxDD':>8}{'trades':>8}{'win':>6}{'avg pos':>9}{'fees %':>8}"
            f"{'invested':>10}{'half 1':>9}{'half 2':>9}",
            flush=True,
        )
        for name, n in VARIANTS.items():
            size = size_of(n)
            limits = dataclasses.replace(
                settings.risk, max_open_positions=n, min_position_pct=size, max_position_pct=size,
                max_portfolio_exposure_pct=min(FILL, n * size),
            )  # fmt: skip
            vcfg = dataclasses.replace(cfg, affordable_pct=size)
            res = simulate(
                frames, {}, limits, start_equity=CAPITAL, fees=india_delivery_fees, slippage=SLIPPAGE,
                buy_source=make_buy_source(ranked, vcfg, DEFAULT_CONFIDENCE),
            )  # fmt: skip
            res = Result(res.equity.loc[start:], [t for t in res.trades if t.entry_date >= start], res.open_at_end)
            s = summarize_run(LiveRun(res, CAPITAL, limits))
            s["h1"], s["h2"] = halves(res.equity)
            traded = sum(t.entry_price * t.qty for t in res.trades)
            s["avg_pos"] = traded / len(res.trades) if res.trades else 0.0
            s["fee_pct"] = sum(t.fees for t in res.trades) / traded if traded else 0.0
            s["invested"] = _invested(res, frames)
            stats[(name, window)] = s
            print(
                f"{name + f' {n}x{size:.1%}':12s}{s['total_return']:+9.0%}{s['cagr']:+8.1%}{s['sharpe']:8.2f}{s['max_drawdown']:8.1%}"
                f"{s['trades']:8d}{s['win_rate']:6.0%}{s['avg_pos']:9,.0f}{s['fee_pct']:8.2%}{s['invested']:10.0%}"
                f"{s['h1']:+9.0%}{s['h2']:+9.0%}",
                flush=True,
            )

    def own(n):
        return all(
            stats[(n, w)]["sharpe"] >= stats[(BASE, w)]["sharpe"] + 0.05
            and stats[(n, w)]["max_drawdown"] >= stats[(BASE, w)]["max_drawdown"] - 0.02
            for w in windows
        ) and stats[(n, "full")]["h1"] > 0 and stats[(n, "full")]["h2"] > 0  # fmt: skip

    def neighbour_ok(n):
        return n == BASE or all(stats[(n, w)]["sharpe"] >= stats[(BASE, w)]["sharpe"] for w in windows)

    print(f"\n== gate against {BASE} (today's live sizing) ==")
    passed = []
    for i, n in enumerate(ORDER):
        if n == BASE:
            continue
        near = [ORDER[j] for j in (i - 1, i + 1) if 0 <= j < len(ORDER)]
        ok = own(n) and all(neighbour_ok(x) for x in near)
        print(f"{n:6s}{'PASS' if ok else 'FAIL'} (own gate {own(n)}, neighbours ok {[x for x in near if neighbour_ok(x)]})")
        if ok:
            passed.append(n)
    best = max(passed, key=lambda n: stats[(n, "last 3y")]["sharpe"]) if passed else None
    print("\nPASSED: " + (f"{', '.join(passed)}; taken: {best}" if best else f"none ({BASE}, today's sizing, stays)"))


def _invested(res: Result, frames) -> float:
    """Average share of the part held in stocks, from the trades' open intervals at their entry value (a rough gauge)."""
    if res.equity.empty:
        return 0.0
    held = pd.Series(0.0, index=res.equity.index)
    for t in res.trades:
        held.loc[t.entry_date : t.exit_date] += t.entry_price * t.qty
    return float(np.mean(np.clip(held / res.equity, 0, 1.5)))


if __name__ == "__main__":
    main()
