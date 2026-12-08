"""Swing: a stop sized to each stock's own daily swing instead of a flat 15% (declared 2026-12-08, before any result).

The lead: 14 of the live account's 24 closed trades left at the 15% stop, mostly stocks whose 14-day ATR was 5-7% of the
price, where 15% is only two or three days' normal range; in the 10-year backtest the stop share rises from 7-16% in the
calmest quarter of entries to 66-70% in the most stretched. A stop of a few ATRs gives a jumpy stock more room and a calm one
less. Never tested on this account before (the 26 Oct and 16 Nov exit tests tried trailing stops, locks and targets).

Rule (fixed): the live configuration (scanner, 12-1 ranking, risk engine, sizes, the 200-day exit, +100% target, fees,
slippage, AI stand-in 0.75) on Angel One daily bars of every NSE stock (research_cache/angel_daily_all); only the stop changes:
  ATR2.5 / ATR3 / ATR4   stop = 2.5 / 3 / 4 x the 14-day ATR as a share of the signal-day close, held within 8%-25%
Sizing does not depend on the stop (a fixed share of equity), as live.

Gate (the exit tests' one): a variant passes only if, against the live 15% stop, its Sharpe is at least 0.05 higher and its
worst drawdown no worse in BOTH the full period and the last 3 years, its return within 10% of the base's in both, both halves
of the full period positive, and its neighbours (ATR3 for ATR2.5 and ATR4; ATR2.5 and ATR4 for ATR3) have a Sharpe at least the
base's in both windows. If several pass, the highest last-3-years Sharpe is taken.

    python scripts/research_swing_atr_stop.py"""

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

VARIANTS = {"base (live 15%)": None, "ATR2.5": 2.5, "ATR3": 3.0, "ATR4": 4.0}
FAMILY = ["ATR2.5", "ATR3", "ATR4"]
LOW, HIGH = 0.08, 0.25


def main() -> None:
    logging.basicConfig(level=logging.WARNING)
    settings = load_settings()
    cfg, capital = screen_config(settings), settings.paper_initial_cash
    bars = load()
    close = pd.DataFrame({s: df["Close"] for s, df in bars.items()}).sort_index()
    high = pd.DataFrame({s: df["High"] for s, df in bars.items()}).reindex(close.index)
    low = pd.DataFrame({s: df["Low"] for s, df in bars.items()}).reindex(close.index)
    volume = pd.DataFrame({s: df["Volume"] for s, df in bars.items()}).reindex(close.index)
    prev = close.shift(1)
    tr = np.maximum(high - low, np.maximum((high - prev).abs(), (low - prev).abs()))
    atr_pct = tr.rolling(14).mean() / close
    print(f"{len(bars)} NSE stocks (Angel One daily), {close.index[0].date()} .. {close.index[-1].date()}", flush=True)

    def stop_fn(k):
        def f(sym, day):
            a = atr_pct.at[day, sym] if day in atr_pct.index else np.nan
            return settings.risk.stop_loss_pct if not np.isfinite(a) else float(min(HIGH, max(LOW, k * a)))

        return f

    stats: dict = {}
    for window, start in (("full", close.index[MOMENTUM_BARS]), ("last 3y", close.index[-1] - pd.DateOffset(years=3))):
        start = close.index[close.index.searchsorted(start)]
        dates = [d for d in close.index if d >= start]
        warm = close.index.searchsorted(start - pd.Timedelta(days=330))
        frames = {s: df.loc[close.index[warm] :] for s, df in bars.items()}
        ranked = ranked_candidates(close, volume, dates, cfg, None)
        print(f"\n=== {window}: {start.date()} .. {close.index[-1].date()} ===")
        print(
            f"{'stop':16s}{'return':>9}{'Sharpe':>8}{'maxDD':>8}{'trades':>8}{'win':>6}{'avg':>8}{'stopped':>9}{'half 1':>9}{'half 2':>9}",
            flush=True,
        )
        for name, k in VARIANTS.items():
            res = simulate(
                frames, {}, settings.risk, start_equity=capital, fees=india_delivery_fees, slippage=SLIPPAGE,
                buy_source=make_buy_source(ranked, cfg, DEFAULT_CONFIDENCE), stop_pct_fn=None if k is None else stop_fn(k),
            )  # fmt: skip
            res = Result(res.equity.loc[start:], [t for t in res.trades if t.entry_date >= start], res.open_at_end)
            s = summarize_run(LiveRun(res, capital, settings.risk))
            s["h1"], s["h2"] = halves(res.equity)
            s["avg"] = float(np.mean([t.return_pct for t in res.trades])) if res.trades else 0.0
            s["stopped"] = float(np.mean([t.reason == "STOP" for t in res.trades])) if res.trades else 0.0
            stats[(name, window)] = s
            print(f"{name:16s}{s['total_return']:+9.0%}{s['sharpe']:8.2f}{s['max_drawdown']:8.1%}{s['trades']:8d}"
                  f"{s['win_rate']:6.0%}{s['avg']:+8.2%}{s['stopped']:9.0%}{s['h1']:+9.0%}{s['h2']:+9.0%}", flush=True)  # fmt: skip

    base, windows = "base (live 15%)", ("full", "last 3y")

    def own(n):
        return all(
            stats[(n, w)]["sharpe"] >= stats[(base, w)]["sharpe"] + 0.05
            and stats[(n, w)]["max_drawdown"] >= stats[(base, w)]["max_drawdown"]
            and stats[(n, w)]["total_return"] >= stats[(base, w)]["total_return"] - 0.10 * abs(stats[(base, w)]["total_return"])
            for w in windows
        ) and stats[(n, "full")]["h1"] > 0 and stats[(n, "full")]["h2"] > 0  # fmt: skip

    def neighbour_ok(n):
        return all(stats[(n, w)]["sharpe"] >= stats[(base, w)]["sharpe"] for w in windows)

    print("\n== gate against the live 15% stop ==")
    passed = []
    for i, n in enumerate(FAMILY):
        near = [FAMILY[j] for j in (i - 1, i + 1) if 0 <= j < len(FAMILY)]
        ok = own(n) and all(neighbour_ok(x) for x in near)
        print(f"{n:16s}{'PASS' if ok else 'FAIL'} (own gate {own(n)}, neighbours ok {[x for x in near if neighbour_ok(x)]})")
        if ok:
            passed.append(n)
    best = max(passed, key=lambda n: stats[(n, "last 3y")]["sharpe"]) if passed else None
    print("\nPASSED: " + (f"{', '.join(passed)}; taken: {best}" if best else "none (the 15% stop stays)"))


if __name__ == "__main__":
    main()
