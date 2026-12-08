"""Swing: also buy stocks turning up from a downtrend (declared 2026-11-23, before any result; the owner's question after OIL was
rejected for trading under its 50- and 200-day averages: "it has potential to earn much").

The live scanner buys only price > MA50 > MA200 (src.engine.rules.uptrend). A stock climbing out of a fall is not bought until
both averages line up again, which can be weeks after the low. Tested here: letting such "turners" in earlier.

Turner (fixed): every live filter except the trend test (a year of bars, fresh data, price, Rs traded value, daily volatility,
RSI(14) < 70; RSI here is Wilder's over the whole history, a close stand-in for the live 400-day window), and
  price above its 50-day average, the 50-day average higher than 10 sessions ago, a close under the 50-day average within the
  last 10 sessions (it has just crossed up), and not already a live candidate (price or the 50-day still under the 200-day).
Exit for a turner (backtest turn_exit_ma=50): while under its 200-day average it is sold after a close under the 50-day
average; once it closes above the 200-day it has the live exits. 15% stop, +100% target, sizes and fees as live.
  TR1  turners join the live list, all ranked by 12-1 momentum together (as live ranks)
  TR2  turners first: up to 3 a day, best 12-1 momentum first, ahead of the live list
  TR3  turners only replace empty slots: the live list first, turners after it

Data: Angel One daily bars, every NSE stock (research_cache/angel_daily_all, splits and bonuses undone as in
research_short_term.py). Windows: full (2017-11 .. 2026-11) and the last 3 years. Gate (as the other swing tests): a variant
passes only if, against the live rule, its Sharpe is at least 0.05 higher and its worst drawdown no worse in BOTH windows, its
return within 10% of the base's in both, and both halves of the full period positive. Also printed, not gated: how the turner
trades themselves did. Today's listings only: survivorship bias lifts every row alike, so only differences are read.

    python scripts/research_swing_turn.py"""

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
from src.data.universe import MOMENTUM_BARS, Candidate, select_candidates  # noqa: E402
from src.engine.costs import SLIPPAGE, india_delivery_fees  # noqa: E402
from src.research.backtest import Result, simulate  # noqa: E402
from src.research.live_backtest import DEFAULT_CONFIDENCE, LiveRun, ranked_candidates, summarize_run  # noqa: E402

VARIANTS = ("base (live)", "TR1", "TR2", "TR3")
TURNERS_FIRST = 3


def wilder_rsi(close: pd.DataFrame, n: int = 14) -> pd.DataFrame:
    d = close.diff()
    up = d.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    return 100 - 100 / (1 + up / dn.replace(0, np.nan))


def turners(close: pd.DataFrame, volume: pd.DataFrame, dates, cfg) -> dict:
    ma50, ma200 = close.rolling(50).mean(), close.rolling(200).mean()
    rising = ma50 > ma50.shift(10)
    under_recently = (close < ma50).astype(float).rolling(10).max().shift(1) > 0
    not_live = (close <= ma200) | (ma50 <= ma200)
    tv = (close * volume).rolling(20).mean()
    vol = close.pct_change(fill_method=None).rolling(63).std()
    rsi = wilder_rsi(close)
    bars = close.notna().cumsum()
    mom = close.shift(21) / close.shift(252) - 1
    mom63 = close / close.shift(63) - 1
    ok = (
        (close > ma50) & rising & under_recently & not_live & (close >= cfg.min_price) & (tv >= cfg.min_traded_value)
        & (vol <= cfg.max_daily_volatility) & (rsi < 70) & (bars >= MOMENTUM_BARS + 1) & mom.notna()
    )  # fmt: skip
    out = {}
    for d in dates:
        row = ok.loc[d]
        syms = row.index[row.fillna(False).to_numpy(bool)]
        found = [
            Candidate(s, float(close.at[d, s]), float(mom63.at[d, s]), float(rsi.at[d, s]), float(tv.at[d, s]),
                      float(vol.at[d, s]), float(mom.at[d, s]))
            for s in syms
        ]  # fmt: skip
        out[d] = sorted(found, key=lambda c: c.score, reverse=True)
    return out


def source(live, turn, cfg, how):
    def pick(day, portfolio):
        a, t = live.get(day, []), turn.get(day, [])
        if how == "TR1":
            ordered = sorted(a + t, key=lambda c: c.score, reverse=True)
        elif how == "TR2":
            ordered = t[:TURNERS_FIRST] + a
        else:
            ordered = a + t
        picks = select_candidates(ordered, cfg.max_candidates, portfolio.equity, cfg.affordable_pct)
        return [(c.symbol, DEFAULT_CONFIDENCE) for c in picks]

    return pick


def main() -> None:
    logging.basicConfig(level=logging.WARNING)
    settings = load_settings()
    cfg, capital = screen_config(settings), settings.paper_initial_cash
    bars = load()
    close = pd.DataFrame({s: df["Close"] for s, df in bars.items()}).sort_index()
    volume = pd.DataFrame({s: df["Volume"] for s, df in bars.items()}).sort_index()
    print(f"{len(bars)} NSE stocks (Angel One daily), {close.index[0].date()} .. {close.index[-1].date()}", flush=True)
    stats: dict = {}
    for window, start in (("full", close.index[MOMENTUM_BARS]), ("last 3y", close.index[-1] - pd.DateOffset(years=3))):
        start = close.index[close.index.searchsorted(start)]
        dates = [d for d in close.index if d >= start]
        warm = close.index.searchsorted(start - pd.Timedelta(days=330))
        frames = {s: df.loc[close.index[warm] :] for s, df in bars.items()}
        live = ranked_candidates(close, volume, dates, cfg, None)
        turn = turners(close, volume, dates, cfg)
        per_day = np.mean([len(turn[d]) for d in dates])
        print(f"\n=== {window}: {start.date()} .. {close.index[-1].date()} (turners a day: {per_day:.1f}) ===")
        print(f"{'entry':13s}{'return':>9}{'Sharpe':>8}{'maxDD':>8}{'trades':>8}{'win':>6}{'avg':>8}{'half 1':>9}{'half 2':>9}"
              f"{'turner trades':>15}{'their avg':>11}", flush=True)  # fmt: skip
        for name in VARIANTS:
            base = name == "base (live)"
            src = source(live, {}, cfg, "TR3") if base else source(live, turn, cfg, name)
            res = simulate(
                frames, {}, settings.risk, start_equity=capital, fees=india_delivery_fees, slippage=SLIPPAGE,
                buy_source=src, turn_exit_ma=None if base else 50,
            )  # fmt: skip
            res = Result(res.equity.loc[start:], [t for t in res.trades if t.entry_date >= start], res.open_at_end)
            s = summarize_run(LiveRun(res, capital, settings.risk))
            s["h1"], s["h2"] = halves(res.equity)
            s["avg"] = float(np.mean([t.return_pct for t in res.trades])) if res.trades else 0.0
            tset = {(d, c.symbol) for d, cs in turn.items() for c in cs}
            mine = [t for t in res.trades if (close.index[close.index.searchsorted(t.entry_date) - 1], t.symbol) in tset]
            stats[(name, window)] = s
            print(f"{name:13s}{s['total_return']:+9.0%}{s['sharpe']:8.2f}{s['max_drawdown']:8.1%}{s['trades']:8d}"
                  f"{s['win_rate']:6.0%}{s['avg']:+8.2%}{s['h1']:+9.0%}{s['h2']:+9.0%}"
                  f"{len(mine):>15d}{(np.mean([t.return_pct for t in mine]) if mine else 0):>+11.2%}", flush=True)  # fmt: skip

    base, windows = "base (live)", ("full", "last 3y")
    print("\n== gate against the live rule ==")
    passed = []
    for name in VARIANTS[1:]:
        ok = (
            all(
                stats[(name, w)]["sharpe"] >= stats[(base, w)]["sharpe"] + 0.05
                and stats[(name, w)]["max_drawdown"] >= stats[(base, w)]["max_drawdown"]
                and stats[(name, w)]["total_return"] >= stats[(base, w)]["total_return"] - 0.10 * abs(stats[(base, w)]["total_return"])
                for w in windows
            )
            and stats[(name, "full")]["h1"] > 0
            and stats[(name, "full")]["h2"] > 0
        )  # fmt: skip
        print(f"{name:13s}{'PASS' if ok else 'FAIL'}")
        if ok:
            passed.append(name)
    best = max(passed, key=lambda n: stats[(n, "last 3y")]["sharpe"]) if passed else None
    print("\nPASSED: " + (f"{', '.join(passed)}; taken: {best}" if best else "none (the live rule stays)"))


if __name__ == "__main__":
    main()
