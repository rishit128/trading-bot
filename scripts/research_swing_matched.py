"""Compare monthly hold-to-rank-30 to a mechanical replay of swing-v8.

Both start with Rs 32,500, the reference stock sleeve, and use the same
sector-mapped NSE companies, date range and modeled fees. Replay the current
rules with their seven-slot reference sizing and the repo's historical AI
confidence stand-in. The monthly rules keep five slots. No ETF purchases.
No historical AI or sector veto is replayed. The result compares packages
of rules, including different sizing, and cannot isolate a single live edit.
"""

import argparse
import json
from dataclasses import replace

import numpy as np
import pandas as pd
from research_short_term import load
from research_swing_gradual import ETF, ROOT, load_panels, ranks, simulate

from src.app.wiring import screen_config
from src.config import load_settings
from src.data.universe import MOMENTUM_BARS, rank, screen_arrays
from src.engine.costs import SLIPPAGE, india_delivery_fees
from src.research.backtest import simulate as replay
from src.research.live_backtest import LIVE_LOOKBACK_DAYS, make_buy_source

CAPITAL = 32_500.0
WINDOWS = (("2019-01-01", "2023-12-31"), ("2024-01-01", "2026-11-11"))


def daily_ranked(bars, days, signals, cfg):
    """Skip provably rejected contiguous histories before calling the actual scanner."""
    close = pd.DataFrame({s: f["Close"] for s, f in bars.items()}).reindex(days)
    volume = pd.DataFrame({s: f["Volume"] for s, f in bars.items()}).reindex(days)
    prices, volumes = close.to_numpy(), volume.to_numpy()
    columns = close.columns
    contiguous = close.rolling(200).count().eq(200)
    trend = close.gt(close.rolling(50).mean()) & close.rolling(50).mean().gt(close.rolling(200).mean())
    liquid = (close * volume).rolling(20).mean().ge(cfg.min_traded_value)
    rejects = (contiguous & ~(trend & liquid & close.ge(cfg.min_price))).to_numpy()
    out = {}
    for day in signals:
        end = days.get_loc(day) + 1
        begin = days.searchsorted(day - pd.Timedelta(days=LIVE_LOOKBACK_DAYS))
        price = prices[begin:end]
        valid = np.isfinite(price)
        candidates = []
        for j in np.flatnonzero((valid.sum(axis=0) >= MOMENTUM_BARS) & ~rejects[end - 1]):
            rows = np.flatnonzero(valid[:, j])
            candidate = screen_arrays(columns[j], price[rows, j], volumes[begin:end][rows, j], days[begin + rows[-1]], day, cfg)
            if candidate is not None:
                candidates.append(candidate)
        out[day] = rank(candidates, len(candidates))
    return out


def report(name, equity, sells):
    values = np.r_[CAPITAL, equity]
    returns = values[1:] / values[:-1] - 1
    cagr = (values[-1] / CAPITAL) ** (252 / len(equity)) - 1
    drawdown = (values / np.maximum.accumulate(values) - 1).min()
    sharpe = returns.mean() / returns.std(ddof=1) * np.sqrt(252)
    print(f"{name:10s} Rs {values[-1]:9,.0f}  CAGR {cagr:6.1%}  DD {drawdown:6.1%}  Sharpe {sharpe:4.2f}  sells {sells}")


def concentration_check(panels, monthly):
    start, stop = WINDOWS[-1]
    panels = [frame.loc[:stop] for frame in panels]
    for excluded in ({"CUPID"}, {"CUPID", "STLTECH"}):
        print(f"Post-hoc stress, exclude {', '.join(sorted(excluded))}")
        reduced = {day: [s for s in names if s not in excluded] for day, names in monthly.items()}
        for costs in (1, 2):
            for retention in (2, 6):
                result = simulate(*panels, start, reduced, costs, retention_multiple=retention, capital=CAPITAL)
                report(f"{costs}x keep {retention * 5}", result[0], len(result[4]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--concentration-check", action="store_true", help="Exclude recent top contributors in both monthly rules"
    )
    stress = parser.parse_args().concentration_check
    raw, opens, close, turnover = load_panels()
    days = close.index
    sectors = json.loads((ROOT / "research_cache" / "sectors.json").read_text())
    symbols = [s for s in close if sectors.get(s)]
    signal_starts = [days[days.searchsorted(start) - 1] for start, _ in WINDOWS]
    month_ends = close.groupby(days.to_period("M")).tail(1).index
    dates = month_ends[month_ends >= signal_starts[0]].union(signal_starts)
    columns = [*symbols, ETF]
    monthly = ranks(close[columns], opens[columns], turnover[columns], dates)["raw"]
    if stress:
        concentration_check((raw, opens, close), monthly)
        return
    bars = {s: f.loc[f.index.intersection(days)] for s, f in load().items() if s in symbols}
    settings = load_settings()
    size = 0.135
    limits = replace(
        settings.risk, max_open_positions=7, min_position_pct=size, max_position_pct=size, max_portfolio_exposure_pct=7 * size
    )
    cfg = replace(screen_config(settings), affordable_pct=size)
    print(f"Ranking {len(bars)} stocks on {len(days[days >= signal_starts[0]])} sessions", flush=True)
    ranked = daily_ranked(bars, days, days[days >= signal_starts[0]], cfg)
    for (start, stop), signal_start in zip(WINDOWS, signal_starts, strict=True):
        frames = {s: f.loc[signal_start - pd.Timedelta(days=400) : stop] for s, f in bars.items()}
        frames = {s: f for s, f in frames.items() if len(f)}
        pick_current = make_buy_source({d: picks for d, picks in ranked.items() if d >= signal_start}, cfg)
        for costs in (1, 2):
            print(f"{start} through {stop} / {costs}x costs", flush=True)

            def fees(side, value, multiplier=costs):
                return multiplier * india_delivery_fees(side, value)

            existing = replay(
                frames, {}, limits, start_equity=CAPITAL, fees=fees, slippage=SLIPPAGE * costs, buy_source=pick_current
            )
            report("swing-v8", existing.equity.loc[start:], len(existing.trades))
            panels = [f.loc[:stop] for f in (raw, opens, close)]
            for retention in (2, 6):
                pnl = {}
                candidate = simulate(
                    *panels, start, monthly, costs, retention_multiple=retention, capital=CAPITAL, contributions=pnl
                )
                report(f"keep {retention * 5}", candidate[0], len(candidate[4]))
                gain = candidate[0].iloc[-1] - CAPITAL
                assert np.isclose(sum(pnl.values()), gain)
                leaders = sorted(pnl.items(), key=lambda pair: pair[1], reverse=True)[:3]
                print(f"  top three {[(s, round(p)) for s, p in leaders]} of net gain Rs {gain:,.0f}", flush=True)


if __name__ == "__main__":
    main()
