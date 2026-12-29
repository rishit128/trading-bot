"""Compare rank changes on the mechanical swing-v8 simulator with free local bars.

Fix rules before the run. Use the actual scanner and identical position sizing,
costs and exits. Compare 12-1 momentum, 12-1 divided by scanner volatility, and
equal-weight sector relative strength (25% of candidate rank, 75% stock rank).
Sector strength is the last 63 sessions' median stock return within the
company's mapped sector, using liquid stocks and excluding the candidate.
Check a 50% sector weight as a sensitivity check. Periods are historical
regime checks using previously seen dates. No training or parameter fitting.
"""

import json
from dataclasses import replace

import numpy as np
import pandas as pd
from research_short_term import load
from research_swing_matched import CAPITAL, ROOT, daily_ranked

from src.app.wiring import screen_config
from src.config import load_settings
from src.engine.costs import SLIPPAGE, india_delivery_fees
from src.research.backtest import simulate
from src.research.live_backtest import make_buy_source

WINDOWS = (("2019-01-01", "2023-12-31"), ("2024-01-01", "2026-11-11"))


def rank_variants(bars, days, baseline, sectors, liquidity_floor):
    close = pd.DataFrame({s: f.Close for s, f in bars.items()}).reindex(days)
    volume = pd.DataFrame({s: f.Volume for s, f in bars.items()}).reindex(days)
    liquid = (close * volume).rolling(20).mean().ge(liquidity_floor)
    gains = (close / close.shift(63) - 1).where(liquid)
    groups = {sector: np.flatnonzero([sectors[s] == sector for s in close]) for sector in set(sectors[s] for s in close)}
    choices = {"momentum": baseline, "vol_adjusted": {}, "sector25": {}, "sector50": {}}
    for day, candidates in baseline.items():
        if not candidates:
            for name in ("vol_adjusted", "sector25", "sector50"):
                choices[name][day] = []
            continue
        choices["vol_adjusted"][day] = sorted(candidates, key=lambda c: c.score / max(c.daily_volatility, 0.005), reverse=True)
        row = gains.loc[day]
        values = row.to_numpy()
        peers = {sector: np.sort(values[idx][np.isfinite(values[idx])]) for sector, idx in groups.items()}
        medians = {sector: np.median(returns) for sector, returns in peers.items() if len(returns) >= 10}
        scores = []
        for candidate in candidates:
            sector = sectors[candidate.symbol]
            returns = peers[sector]
            own = row.at[candidate.symbol]
            if np.isfinite(own):
                removed = np.searchsorted(returns, own)
                count = len(returns) - 1
                lo, hi = (count - 1) // 2, count // 2
                median = (returns[lo + (lo >= removed)] + returns[hi + (hi >= removed)]) / 2 if count >= 10 else None
            else:
                median = medians.get(sector)
            other = [value for name, value in medians.items() if name != sector]
            scores.append(sum(value < median for value in other) / len(other) if median is not None and other else 0.5)
        stock = pd.Series([c.score for c in candidates]).rank(pct=True).to_numpy()
        for name, weight in (("sector25", 0.25), ("sector50", 0.50)):
            rank = np.argsort(-((1 - weight) * stock + weight * np.array(scores)), kind="stable")
            choices[name][day] = [candidates[i] for i in rank]
    return choices


def metrics(equity, trades):
    equity = np.r_[CAPITAL, equity]
    change = np.diff(equity) / equity[:-1]
    pnl = np.array([(t.exit_price - t.entry_price) * t.qty - t.fees for t in trades])
    wins, losses = pnl[pnl > 0], pnl[pnl < 0]
    downside = np.sqrt(np.mean(np.minimum(change, 0) ** 2))
    dates = [(t.exit_date - t.entry_date).days for t in trades]
    return {
        "end": round(equity[-1], 2),
        "cagr": round((equity[-1] / CAPITAL) ** (252 / len(change)) - 1, 4),
        "dd": round((equity / np.maximum.accumulate(equity) - 1).min(), 4),
        "sharpe": round(change.mean() / change.std(ddof=1) * np.sqrt(252), 3) if change.std() else None,
        "sortino": round(change.mean() / downside * np.sqrt(252), 3) if downside else None,
        "trades": len(pnl),
        "win": round(len(wins) / len(pnl), 3) if len(pnl) else None,
        "avg_win": round(wins.mean(), 2) if len(wins) else None,
        "avg_loss": round(losses.mean(), 2) if len(losses) else None,
        "pf": round(wins.sum() / -losses.sum(), 3) if len(losses) else None,
        "expectancy": round(pnl.mean(), 2) if len(pnl) else None,
        "days": round(np.mean(dates), 1) if dates else None,
        "fees": round(sum(t.fees for t in trades), 2),
        "closed_roundtrip_turnover": round(sum((t.entry_price + t.exit_price) * t.qty for t in trades) / equity.mean(), 2),
    }


def main():
    sectors = json.loads((ROOT / "research_cache" / "sectors.json").read_text())
    cache = ROOT / "research_cache" / "angel_daily" / "NIFTYBEES.pkl"
    benchmark = pd.read_pickle(cache)
    days = benchmark.index
    bars = {s: f.loc[f.index.intersection(days)] for s, f in load().items() if sectors.get(s)}
    settings = load_settings()
    size = 0.135
    limits = replace(
        settings.risk, max_open_positions=7, min_position_pct=size, max_position_pct=size, max_portfolio_exposure_pct=7 * size
    )
    cfg = replace(screen_config(settings), affordable_pct=size)
    starts = [days[days.searchsorted(start) - 1] for start, _ in WINDOWS]
    print(f"Scanning {len(bars)} stocks", flush=True)
    baseline = daily_ranked(bars, days, days[days >= starts[0]], cfg)
    print("Preparing ranks", flush=True)
    variants = rank_variants(bars, days, baseline, sectors, cfg.min_traded_value)
    for (start, end), signal in zip(WINDOWS, starts, strict=True):
        slices = {s: f.loc[signal - pd.Timedelta(days=400) : end] for s, f in bars.items()}
        slices = {s: f for s, f in slices.items() if len(f)}
        for costs in (1, 2):

            def fee(side, value, multiplier=costs):
                return multiplier * india_delivery_fees(side, value)

            b = benchmark.loc[start:end]
            buy_price = b.Open.iloc[0] * (1 + SLIPPAGE * costs)
            units = int(CAPITAL / (buy_price + fee("BUY", buy_price)))
            value = units * buy_price
            bench_curve = CAPITAL - value - fee("BUY", value) + units * b.Close
            print(start, costs, "NIFTYBEES", metrics(bench_curve, []), flush=True)
            for name, ranked in variants.items():
                picks = make_buy_source({d: rows for d, rows in ranked.items() if signal <= d <= pd.Timestamp(end)}, cfg)
                result = simulate(slices, {}, limits, start_equity=CAPITAL, fees=fee, slippage=SLIPPAGE * costs, buy_source=picks)
                print(start, costs, name, metrics(result.equity.loc[start:end], result.trades), flush=True)


if __name__ == "__main__":
    main()
