"""Intraday entries near the 52-week high (declared 2026-12-08, before any result on these bars; the lead came from the live
accounts: ORB trades in the lower half of their 52-week range lost -0.77% a trade (28) and those at 80-95% made +1.63% (12);
gap-only showed the same order, -0.86% to +0.35%; 156 live trades, too few to act on).

Data: the 8-year Angel One 5-minute cache (research_cache/angel5m, 200 stocks, 2018 on; scripts/research_new_intraday.load).
Today's list, so survivorship lifts every group alike; only the differences between groups are read.

Position in the 52-week range (fixed): (previous close - lowest low) / (highest high - lowest low) over the 252 sessions before
the day (daily highs and lows from the 5-minute bars), at least 200 of them present; nothing from the day itself.

Signal sets (fixed; each signal is taken, no position limit; net = gross less the intraday fees on Rs 5,000 and 0.10% slippage):
  ORB      the live orb-v6 signal (src.intraday.strategy.first_breakout, 09:15 bar range, entries 09:20-14:00), bought at the next
           bar's open, stop at the 09:15 bar's low (at the stop, or the open when a bar opens below it), else out at the 15:15 open
  ORB-L    the ORB signals in a leader on a strong tape, as orb-v7 on a list: the stock 2% or more over its previous close at the
           signal bar and at least 60% of the 200 stocks above their previous close at that bar
  GAP      gaponly: an open 2% or more over the previous close, bought at the 09:25 bar's close, stop at the low of the first
           three bars, out at the 15:15 open; not when the stock rose more than 3% the session before (gaponly-v4)

The cut (fixed in advance, from the live split): position >= 0.80, the top fifth of the range. For each set it passes, and
would become that account's filter, only if ALL hold:
  1. the >= 0.80 group's mean net (mean of daily means) is above zero with date-clustered t >= 2.0;
  2. that mean is above zero in both halves of the period by date and from 2024-11-20 (the recent market);
  3. on dates holding both groups, (>= 0.80) minus (< 0.80) is above zero with t >= 2.0.
The four live buckets (< 0.5, 0.5-0.8, 0.8-0.95, >= 0.95) are printed for information; no other cut is chosen from them.

    python scripts/research_range52w.py [--record]"""

import csv
import sys
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from scripts.research_new_intraday import EXIT_SLOT, FEES, LAST_SLOT, RECENT_FROM, TRIALS, daily, load  # noqa: E402
from src.engine.costs import SLIPPAGE  # noqa: E402
from src.intraday.strategy import GAP_MIN, GAP_ONLY_MAX_PRIOR_RISE, ORB_ENTRY_FROM, ORB_RANGE_BARS, first_breakout  # noqa: E402

COST = FEES + 2 * SLIPPAGE
CUT, LOOKBACK, MIN_SESSIONS = 0.80, 252, 200
GAP_SLOT = 2  # the 09:25 bar
BUCKETS = [-np.inf, 0.5, 0.8, 0.95, np.inf]
LABELS = ["< 0.5", "0.5-0.8", "0.8-0.95", ">= 0.95"]


def range_position(d_high, d_low, d_close):
    """(stocks, days): the previous close's place in the 252 sessions before the day; NaN without 200 of them."""
    hi = pd.DataFrame(d_high.T).rolling(LOOKBACK, min_periods=MIN_SESSIONS).max().shift(1).to_numpy().T
    lo = pd.DataFrame(d_low.T).rolling(LOOKBACK, min_periods=MIN_SESSIONS).min().shift(1).to_numpy().T
    prev = pd.DataFrame(d_close.T).ffill().shift(1).to_numpy().T
    with np.errstate(all="ignore"):
        return (prev - lo) / (hi - lo), prev


def exit_price(o, l, s, d, buy, stop, c):
    end = o[s, d, EXIT_SLOT] if not np.isnan(o[s, d, EXIT_SLOT]) else c[s, d, LAST_SLOT]
    if np.isnan(end):
        return None
    for k in range(buy, EXIT_SLOT):
        if not np.isnan(l[s, d, k]) and l[s, d, k] <= stop:
            return min(o[s, d, k], stop) if not np.isnan(o[s, d, k]) else stop
    return end


def trades() -> pd.DataFrame:
    names, days, bars, _, _ = load()
    o, h, l, c, v = (bars[k].astype(float) for k in range(5))
    d_open, d_high, d_low, d_close, _, _ = daily(o, h, l, c, v)
    pos, prev = range_position(d_high, d_low, d_close)
    with np.errstate(all="ignore"):
        up_share = np.nanmean(np.where(np.isnan(c), np.nan, c > prev[..., None]), axis=0)  # (days, slots)
        prior_rise = prev / pd.DataFrame(d_close.T).ffill().shift(2).to_numpy().T - 1
    minutes = 555 + 5 * np.arange(o.shape[-1])
    rows = []
    for s in range(len(names)):
        for d in range(len(days)):
            if np.isnan(pos[s, d]) or np.isnan(prev[s, d]):
                continue
            have = ~np.isnan(c[s, d])
            if not have[0] or have.sum() < 10:
                continue
            # gap-only
            if have[:3].all() and d_open[s, d] / prev[s, d] - 1 >= GAP_MIN and not (prior_rise[s, d] > GAP_ONLY_MAX_PRIOR_RISE):
                entry, stop = c[s, d, GAP_SLOT], np.nanmin(l[s, d, :3])
                if entry > stop:
                    out = exit_price(o, l, s, d, GAP_SLOT + 1, stop, c)
                    if out is not None:
                        rows.append(("GAP", days[d], names[s], pos[s, d], out / entry - 1 - COST))
            # ORB
            slots = np.flatnonzero(have)
            hit = first_breakout(
                h[s, d, slots], l[s, d, slots], c[s, d, slots], np.nan_to_num(v[s, d, slots]), minutes[slots],
                range_bars=ORB_RANGE_BARS, entry_from=ORB_ENTRY_FROM,
            )  # fmt: skip
            if hit is None:
                continue
            signal = int(slots[hit.index])
            buy = signal + 1
            if buy >= EXIT_SLOT:
                continue
            entry = o[s, d, buy] if not np.isnan(o[s, d, buy]) else c[s, d, signal]
            out = exit_price(o, l, s, d, buy, hit.range_low, c)
            if out is None:
                continue
            net = out / entry - 1 - COST
            rows.append(("ORB", days[d], names[s], pos[s, d], net))
            if c[s, d, signal] / prev[s, d] - 1 >= 0.02 and up_share[d, signal] >= 0.60:
                rows.append(("ORB-L", days[d], names[s], pos[s, d], net))
    return pd.DataFrame(rows, columns=["set", "day", "symbol", "pos", "net"])


def daily_t(per_day: pd.Series) -> float:
    return float(per_day.mean() / (per_day.std() / np.sqrt(len(per_day)))) if len(per_day) > 2 else float("nan")


def judge(t: pd.DataFrame) -> dict:
    top, rest = t[t.pos >= CUT], t[t.pos < CUT]
    per = top.groupby("day")["net"].mean().sort_index()
    half = len(per) // 2
    recent = per[per.index >= RECENT_FROM]
    both = pd.concat([per.rename("top"), rest.groupby("day")["net"].mean().rename("rest")], axis=1).dropna()
    diff = both["top"] - both["rest"]
    out = {
        "n_top": len(top), "dates": len(per), "mean": per.mean(), "t": daily_t(per), "h1": per.iloc[:half].mean(),
        "h2": per.iloc[half:].mean(), "recent": recent.mean() if len(recent) else float("nan"), "n_recent": int(len(recent)),
        "diff": diff.mean(), "diff_t": daily_t(diff), "rest_mean": rest.groupby("day")["net"].mean().mean(),
    }  # fmt: skip
    why = []
    if not (out["mean"] > 0 and out["t"] >= 2.0):
        why.append(f"top mean {out['mean']:+.3%} t {out['t']:.1f}")
    if not (out["h1"] > 0 and out["h2"] > 0 and out["recent"] > 0):
        why.append(f"halves {out['h1']:+.3%}/{out['h2']:+.3%}, recent {out['recent']:+.3%}")
    if not (out["diff"] > 0 and out["diff_t"] >= 2.0):
        why.append(f"top minus rest {out['diff']:+.3%} t {out['diff_t']:.1f}")
    out["pass"], out["why"] = not why, "; ".join(why) or "PASS"
    return out


def main() -> None:
    t = trades()
    print(f"{len(t)} signals, {t.day.min().date()} .. {t.day.max().date()}; cost {COST:.3%} a round trip\n")
    results = {}
    for name in ("ORB", "ORB-L", "GAP"):
        g = t[t.set == name]
        b = g.groupby(pd.cut(g.pos, BUCKETS, labels=LABELS), observed=True)["net"]
        print(f"{name}: {len(g)} signals, mean net {g.net.mean():+.3%}")
        for label, part in b:
            per = part.groupby(g.loc[part.index, "day"]).mean()
            print(
                f"   {label:9s} n {len(part):>7,}  mean {part.mean():+.3%}  win {(part > 0).mean():.0%}  t(by date) {daily_t(per):+.1f}"
            )
        r = results[name] = judge(g)
        print(
            f"   cut >= {CUT:.2f}: n {r['n_top']:,} on {r['dates']} dates, mean of daily means {r['mean']:+.3%} (t {r['t']:+.1f}), "
            f"halves {r['h1']:+.3%} / {r['h2']:+.3%}, recent {r['recent']:+.3%} ({r['n_recent']} dates); rest {r['rest_mean']:+.3%}; "
            f"top minus rest {r['diff']:+.3%} (t {r['diff_t']:+.1f})"
        )
        print(f"   -> {'PASS' if r['pass'] else 'FAIL: ' + r['why']}\n")
    if "--record" in sys.argv:
        with TRIALS.open("a", newline="") as f:
            w = csv.writer(f)
            for name, r in results.items():
                w.writerow([date.today().isoformat(), f"52W-{name}", 1, "intraday",
                            f"52-week range filter: {name} signals only when the previous close is in the top fifth of its 252-session range",
                            "Angel One 5-minute bars 2018 on, 200 stocks", r["n_top"], f"{r['mean'] * 100:+.3f}", f"{r['t']:.1f}",
                            "pass" if r["pass"] else "fail", "scripts/research_range52w.py"])  # fmt: skip


if __name__ == "__main__":
    main()
