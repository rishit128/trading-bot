"""Swing: buy candidates with a recent "results-like" jump first (declared 2026-12-08, before any result).

The lead: on the live account (7 weeks, 11 stocks) rule BUYs with a good-news exchange filing in the 30 days before rose +8.6%
over the next 20 sessions (94% up) against +3.1% for those with none. Filings exist only since 2026-10-21, so the idea is
tested here through its footprint in price: a strong news day is usually a large up-move on heavy volume, which the 10-year
Angel One daily bars do show. Price-based post-news drift is the well-documented effect; this asks whether it adds to the
12-1 momentum ranking. No AI is involved, so nothing here can leak from a model's memory.

"Jump" (fixed): in the 20 sessions up to the signal day, a session whose close is at least 5% over the previous close on
volume at least 3x the median of the 50 sessions before it.

Variants (all else live: scanner, risk engine, sizes, stop, 200-day exit, target, fees, slippage, AI stand-in 0.75):
  FIRST   candidates with a jump are bought first, each group in the usual 12-1 order (the redesign's proposed ranking)
  ONLY    only candidates with a jump are bought (shown for scale; not a proposal)

Gate (the exit tests' one): FIRST passes only if, against the live ranking, its Sharpe is at least 0.05 higher and its worst
drawdown no worse in BOTH the full period and the last 3 years, its return within 10% of the base's in both (or higher),
and both halves of the full period are positive.

    python scripts/research_swing_news_jump.py"""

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

JUMP, VOL_X, WINDOW, BASE_DAYS = 0.05, 3.0, 20, 50


def main() -> None:
    logging.basicConfig(level=logging.WARNING)
    settings = load_settings()
    cfg, capital = screen_config(settings), settings.paper_initial_cash
    bars = load()
    close = pd.DataFrame({s: df["Close"] for s, df in bars.items()}).sort_index()
    volume = pd.DataFrame({s: df["Volume"] for s, df in bars.items()}).reindex(close.index)
    up = close / close.shift(1) - 1
    base_vol = volume.shift(1).rolling(BASE_DAYS, min_periods=30).median()
    jump_day = (up >= JUMP) & (volume >= VOL_X * base_vol)
    recent = jump_day.astype(float).rolling(WINDOW, min_periods=1).max().fillna(0).astype(bool)
    print(f"{len(bars)} NSE stocks (Angel One daily), {close.index[0].date()} .. {close.index[-1].date()}", flush=True)

    def reorder(ranked, only=False):
        out = {}
        for d, cands in ranked.items():
            flag = recent.loc[d] if d in recent.index else None
            hit = [c for c in cands if flag is not None and bool(flag.get(c.symbol, False))]
            out[d] = hit if only else hit + [c for c in cands if c not in hit]
        return out

    stats: dict = {}
    for window, start in (("full", close.index[MOMENTUM_BARS]), ("last 3y", close.index[-1] - pd.DateOffset(years=3))):
        start = close.index[close.index.searchsorted(start)]
        dates = [d for d in close.index if d >= start]
        warm = close.index.searchsorted(start - pd.Timedelta(days=330))
        frames = {s: df.loc[close.index[warm] :] for s, df in bars.items()}
        ranked = ranked_candidates(close, volume, dates, cfg, None)
        n_c = pd.Series({d: len(v) for d, v in ranked.items()})
        n_j = pd.Series({d: len(reorder({d: v}, only=True)[d]) for d, v in ranked.items()})
        print(f"\n=== {window}: {start.date()} .. {close.index[-1].date()} ===")
        print(
            f"candidates a day: median {n_c.median():.0f} (top {cfg.max_candidates} considered); with a jump: median "
            f"{n_j.median():.0f}, days with at least one {(n_j > 0).mean():.0%}; jump stocks outside the top "
            f"{cfg.max_candidates} on {np.mean([any(i >= cfg.max_candidates for i, c in enumerate(v) if bool(recent.loc[d].get(c.symbol, False))) for d, v in ranked.items()]):.0%} of days"
        )
        print(
            f"{'ranking':10s}{'return':>9}{'Sharpe':>8}{'maxDD':>8}{'trades':>8}{'win':>6}{'avg':>8}{'half 1':>9}{'half 2':>9}",
            flush=True,
        )
        for name, feed in (("base", ranked), ("FIRST", reorder(ranked)), ("ONLY", reorder(ranked, only=True))):
            res = simulate(
                frames, {}, settings.risk, start_equity=capital, fees=india_delivery_fees, slippage=SLIPPAGE,
                buy_source=make_buy_source(feed, cfg, DEFAULT_CONFIDENCE),
            )  # fmt: skip
            res = Result(res.equity.loc[start:], [t for t in res.trades if t.entry_date >= start], res.open_at_end)
            s = summarize_run(LiveRun(res, capital, settings.risk))
            s["h1"], s["h2"] = halves(res.equity)
            s["avg"] = float(np.mean([t.return_pct for t in res.trades])) if res.trades else 0.0
            stats[(name, window)] = s
            print(f"{name:10s}{s['total_return']:+9.0%}{s['sharpe']:8.2f}{s['max_drawdown']:8.1%}{s['trades']:8d}"
                  f"{s['win_rate']:6.0%}{s['avg']:+8.2%}{s['h1']:+9.0%}{s['h2']:+9.0%}", flush=True)  # fmt: skip

    ok = all(
        stats[("FIRST", w)]["sharpe"] >= stats[("base", w)]["sharpe"] + 0.05
        and stats[("FIRST", w)]["max_drawdown"] >= stats[("base", w)]["max_drawdown"]
        and stats[("FIRST", w)]["total_return"] >= stats[("base", w)]["total_return"] - 0.10 * abs(stats[("base", w)]["total_return"])
        for w in ("full", "last 3y")
    ) and stats[("FIRST", "full")]["h1"] > 0 and stats[("FIRST", "full")]["h2"] > 0  # fmt: skip
    print(f"\nFIRST: {'PASS' if ok else 'FAIL'}")


if __name__ == "__main__":
    main()
