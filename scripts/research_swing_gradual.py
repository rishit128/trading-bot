"""Standalone, low-turnover swing experiment on cached Angel One daily candles.

Fixed before running: from fresh Rs 50,000 in 2019 and again in 2024, review
quarterly and buy at the next open. Hold at most five positions,
with 20% of equity available for each new name. Retain an incumbent within the
top ten. Rank positive 12-minus-1-month momentum among the 200 most liquid
eligible stocks. The experimental rule uses the strongest momentum half, then
ranks by the fraction of up days minus down days in the formation window
(Da, Gurun, Warachka, doi:10.1093/rfs/hhu003). Cash earns zero. Passive control
is NIFTYBEES and stock-selection control uses the unmodified momentum ranking.

Candidate gate: improve CAGR and Sharpe on raw momentum in both fresh periods,
with no deeper drawdown, and retain that advantage at doubled costs. Also
require CAGR and Sharpe above NIFTYBEES in both periods at normal costs.

Run with venv/bin/python scripts/research_swing_gradual.py from the repo root.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from research_etf_rotation import adjust_splits  # noqa: E402
from research_short_term import CACHE, adjust  # noqa: E402

from src.engine.costs import SLIPPAGE, india_delivery_fees  # noqa: E402

CAPITAL = 50_000
SLOTS = 5
ETF = "NIFTYBEES"
RESTARTS = ("2019-01-01", "2024-01-01")


def load_panels():
    raw, adjusted = {}, {}
    for path in sorted(CACHE.glob("*.pkl")):
        frame = pd.read_pickle(path)
        if len(frame) < 300:
            continue
        frame = frame.astype(float).dropna()
        frame = frame[(frame[["Open", "High", "Low", "Close"]] > 0).all(axis=1)]
        raw[path.stem], adjusted[path.stem] = frame, adjust(frame)
    raw[ETF] = pd.read_pickle(CACHE.parent / "angel_daily" / f"{ETF}.pkl").astype(float)
    adjusted[ETF] = adjust_splits(raw[ETF])
    last_stock_day = max(frame.index.max() for symbol, frame in raw.items() if symbol != ETF and len(frame))
    days = raw[ETF].index[raw[ETF].index <= last_stock_day]

    def panel(frames, column):
        return pd.DataFrame({symbol: frame[column] for symbol, frame in frames.items()}).reindex(days)

    raw_open = panel(raw, "Open")
    close, opens = panel(adjusted, "Close"), panel(adjusted, "Open")
    turnover = panel(raw, "Close") * panel(raw, "Volume")
    return raw_open, opens, close, turnover


def ranks(close, opens, turnover, dates, *, include_high=False):
    momentum = close.shift(21) / close.shift(252) - 1
    gradual = np.sign(close.diff()).rolling(231).mean().shift(21)
    liquidity = turnover.rolling(20).median()
    # Exclude recent unexplained discontinuities using only data known at the signal.
    overnight = opens / close.shift()
    clean = (~overnight.lt(0.7) & ~overnight.gt(1.3)).rolling(252).min().eq(1)
    eligible = (momentum.gt(0) & liquidity.ge(100_000_000) & gradual.notna() & clean).drop(columns=ETF)
    raw_ranks, gradual_ranks, high_ranks = {}, {}, {}
    near_high = (close / close.rolling(252).max()).loc[dates] if include_high else None
    for day in dates:
        symbols = eligible.columns[eligible.loc[day]]
        liquid = liquidity.loc[day, symbols].nlargest(200).index
        ranked = momentum.loc[day, liquid].sort_values(ascending=False, kind="stable")
        raw_ranks[day] = ranked.index.tolist()
        if near_high is not None:
            high_ranks[day] = near_high.loc[day, liquid].sort_values(ascending=False, kind="stable").index.tolist()
        strongest = ranked.head((len(ranked) + 1) // 2).index
        gradual_ranks[day] = gradual.loc[day, strongest].sort_values(ascending=False, kind="stable").index.tolist()
    return (
        {"raw": raw_ranks, "gradual": gradual_ranks, "near_high": high_ranks}
        if include_high
        else {"raw": raw_ranks, "gradual": gradual_ranks}
    )


def simulate(
    raw_open,
    opens,
    close,
    start,
    rank,
    cost_mult,
    slot_limits=None,
    *,
    portfolio_slots=SLOTS,
    retention_multiple=2,
    capital=CAPITAL,
    contributions=None,
):
    # Store units in adjusted-price terms. Convert a fresh fill from whole
    # actual shares using that day's raw open, then let splits preserve value.
    cash, units, entry_amount = float(capital), {}, {}
    fees_paid, slip_paid, buys, missing, stale, extreme = 0.0, 0.0, 0, 0, 0, 0
    trade_pnl, values, exposure = [], [], []
    marks = close.ffill()
    previous = close.shift()
    days = close.index[close.index >= start]
    targets, pending_sales = None, set()
    slip = SLIPPAGE * cost_mult
    for day in days:
        yesterday = close.index[close.index.get_loc(day) - 1]
        if yesterday in rank:
            targets = rank[yesterday]
            slot_limit = slot_limits.get(yesterday, portfolio_slots) if slot_limits is not None else portfolio_slots
            retained = [symbol for symbol in targets[: retention_multiple * portfolio_slots] if symbol in units][:slot_limit]
            pending_sales = set(units).difference(retained)

        for symbol in sorted(pending_sales):
            price = opens.at[day, symbol]
            if not np.isfinite(price):
                missing += 1
                continue
            mid = units.pop(symbol) * price
            proceeds = mid * (1 - slip)
            fee = cost_mult * india_delivery_fees("SELL", proceeds)
            fees_paid += fee
            slip_paid += mid - proceeds
            cash += proceeds - fee
            pnl = proceeds - fee - entry_amount.pop(symbol)
            trade_pnl.append(pnl)
            if contributions is not None:
                contributions[symbol] = contributions.get(symbol, 0.0) + pnl
        pending_sales.intersection_update(units)

        if targets is not None:
            equity = cash + sum(
                qty * (opens.at[day, symbol] if pd.notna(opens.at[day, symbol]) else marks.at[yesterday, symbol])
                for symbol, qty in units.items()
            )
            slots = 1 if targets == [ETF] else portfolio_slots
            for symbol in targets:
                if len(units) >= min(slots, slot_limit):
                    break
                if symbol in units:
                    continue
                actual = raw_open.at[day, symbol]
                if not np.isfinite(actual):
                    missing += 1
                    continue
                fill = actual * (1 + slip)
                budget = min(cash, equity / slots)
                fee_per_share = cost_mult * india_delivery_fees("BUY", fill)
                shares = int(budget / (fill + fee_per_share))
                if shares < 1:
                    continue
                fee = cost_mult * india_delivery_fees("BUY", shares * fill)
                outlay = shares * fill + fee
                cash -= outlay
                units[symbol] = shares * actual / opens.at[day, symbol]
                entry_amount[symbol] = outlay
                fees_paid += fee
                slip_paid += shares * (fill - actual)
                buys += 1
            targets = None
        assert cash >= -1e-8
        market_value = sum(qty * marks.at[day, symbol] for symbol, qty in units.items())
        values.append(cash + market_value)
        exposure.append(market_value / values[-1])
        for symbol in units:
            stale += int(pd.isna(close.at[day, symbol]))
            gap = opens.at[day, symbol] / previous.at[day, symbol]
            extreme += int(gap < 0.7 or gap > 1.3)
    if contributions is not None:
        for symbol, qty in units.items():
            pnl = qty * marks.at[days[-1], symbol] - entry_amount[symbol]
            contributions[symbol] = contributions.get(symbol, 0.0) + pnl
    return pd.Series(values, index=days), fees_paid, slip_paid, buys, trade_pnl, np.mean(exposure), missing, stale, extreme


def report(result):
    curve, fees, slippage, buys, pnl, invested, missing, stale, extreme = result
    values = np.r_[CAPITAL, curve.to_numpy()]
    returns = values[1:] / values[:-1] - 1
    cagr = (values[-1] / CAPITAL) ** (252 / len(curve)) - 1
    sharpe = np.sqrt(252) * returns.mean() / returns.std(ddof=1)
    dd = (values / np.maximum.accumulate(values) - 1).min()
    months = curve.resample("ME").last().pct_change()
    print(
        f"Rs {values[-1]:>9,.0f}  CAGR {cagr:>6.1%}  Sharpe {sharpe:>4.2f}  DD {dd:>6.1%}  "
        f"buys/sells {buys}/{len(pnl)}  fees/slip {fees:,.0f}/{slippage:,.0f}  "
        f"invested {invested:.0%}  up months {int(months.gt(0).sum())}/{months.count()}  "
        f"missing orders/stale marks/extreme held gaps {missing}/{stale}/{extreme}"
    )
    return cagr, sharpe, dd


def main():
    raw_open, opens, close, turnover = load_panels()
    days = close.index
    print(f"{len(close.columns) - 1} stock series, ETF calendar through {days[-1].date()}", flush=True)
    quarter_ends = close.groupby(days.to_period("Q")).tail(1).index
    start_signals = [days[days.searchsorted(start) - 1] for start in RESTARTS]
    dates = quarter_ends[quarter_ends >= start_signals[0]].union(start_signals)
    choices = ranks(close, opens, turnover, dates)
    scores = {}
    for start, signal in zip(RESTARTS, start_signals):
        for costs in (1, 2):
            for name, rank in {**choices, "ETF": {signal: [ETF]}}.items():
                print(f"{start} {costs}x {name:7s}", end="  ")
                scores[(start, costs, name)] = report(simulate(raw_open, opens, close, start, rank, costs))
    beats_raw = all(
        (np.asarray(scores[(start, costs, "gradual")]) - scores[(start, costs, "raw")] >= 0).all()
        and all(a > b for a, b in zip(scores[(start, costs, "gradual")][:2], scores[(start, costs, "raw")][:2]))
        for start in RESTARTS
        for costs in (1, 2)
    )
    beats_etf = all(
        all(a > b for a, b in zip(scores[(start, 1, "gradual")][:2], scores[(start, 1, "ETF")][:2])) for start in RESTARTS
    )
    print(f"Passed gate: {beats_raw and beats_etf}")


if __name__ == "__main__":
    main()
