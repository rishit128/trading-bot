"""Monthly trend following on existing Angel ETF bars, rules fixed before running.

Allocate 50% to NIFTYBEES, 25% JUNIORBEES and 25% GOLDBEES. Each sleeve either
holds its ETF or stays in cash. At the last close of a month, compare the ETF to
its 10-month moving average including the signal close (Faber, SSRN 962461).
Trade at the next open on state changes only. Each sleeve keeps its own cash,
earns zero on cash, and compounds independently without rebalancing.

Compare against the same sleeves held passively and against NIFTYBEES alone.
A follow-up control removes gold and retains the 2:1 equity allocation ratio.
Use three nonoverlapping fresh starts, plus a continuous run. Stress with
double model fees and slippage, and compare 8- and 12-month averages without
selecting either for deployment. To earn a shadow trial, the fixed 10-month rule
must improve full-period CAGR, Sharpe and drawdown over the passive mix at both
cost levels, and beat its Sharpe and drawdown in each subperiod at normal costs.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from research_etf_rotation import CACHE, adjust_splits

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.engine.costs import SLIPPAGE, india_delivery_fees  # noqa: E402

CAPITAL = 50_000
WEIGHTS = {"NIFTYBEES": 0.50, "JUNIORBEES": 0.25, "GOLDBEES": 0.25}
WINDOWS = {
    "full": ("2012", "2026"),
    "early": ("2012", "2019"),
    "middle": ("2020", "2023"),
    "recent": ("2024", "2026"),
}


def load():
    raw = {symbol: pd.read_pickle(CACHE / f"{symbol}.pkl").astype(float) for symbol in WEIGHTS}
    adjusted = {symbol: adjust_splits(frame) for symbol, frame in raw.items()}
    calendar = raw["NIFTYBEES"].index
    for frame in raw.values():
        calendar = calendar.intersection(frame.index)

    def column(frames, name):
        return pd.DataFrame({symbol: frame[name] for symbol, frame in frames.items()}).reindex(calendar)

    prices = column(raw, "Open"), column(adjusted, "Open"), column(adjusted, "Close")
    for panel in prices:
        assert (panel.loc["2010":] > 0).all().all(), "ETF bars must cover all common sessions"
    return prices


def trade_signals(close, months):
    month_ends = close.groupby(close.index.to_period("M")).tail(1)
    signals = month_ends.gt(month_ends.rolling(months).mean())
    # A signal from the close becomes available for the following open.
    return signals.astype("boolean").reindex(close.index).shift().ffill().fillna(False)


def sleeve(raw_open, adj_open, close, invested, initial, costs):
    cash, adjusted_qty, fees, fills = initial, 0.0, 0.0, 0
    curve = []
    slip = costs * SLIPPAGE
    for raw, open_price, close_price, hold in zip(raw_open, adj_open, close, invested, strict=True):
        if hold and not adjusted_qty:
            price = raw * (1 + slip)
            qty = int(cash / (price + costs * india_delivery_fees("BUY", price)))
            if qty:
                value = qty * price
                fee = costs * india_delivery_fees("BUY", value)
                cash -= value + fee
                adjusted_qty = qty * raw / open_price
                fees += fee
                fills += 1
        elif adjusted_qty and not hold:
            value = adjusted_qty * open_price * (1 - slip)
            fee = costs * india_delivery_fees("SELL", value)
            cash += value - fee
            adjusted_qty = 0.0
            fees += fee
            fills += 1
        assert cash >= -1e-8
        curve.append(cash + adjusted_qty * close_price)
    return np.array(curve), fills, fees


def summarize(equity):
    values = np.r_[CAPITAL, equity]
    returns = values[1:] / values[:-1] - 1
    return (
        (values[-1] / CAPITAL) ** (252 / len(equity)) - 1,
        returns.mean() / returns.std(ddof=1) * np.sqrt(252),
        (values / np.maximum.accumulate(values) - 1).min(),
    )


def main():
    raw, opens, close = load()
    signals = {f"trend{months}": trade_signals(close, months) for months in (8, 10, 12)}
    passive = pd.DataFrame(True, index=close.index, columns=close.columns)
    stocks_only = {"NIFTYBEES": 2 / 3, "JUNIORBEES": 1 / 3}
    comparisons = {"nifty": passive, "equities": passive, "mix": passive, **signals}
    allocations = {"nifty": {"NIFTYBEES": 1.0}, "equities": stocks_only}
    scores = {}
    for window, (start, stop) in WINDOWS.items():
        dates = close.loc[start:stop].index
        print(f"{window} {dates[0].date()} through {dates[-1].date()}")
        for costs in (1, 2):
            for name, wanted in comparisons.items():
                weights = allocations.get(name, WEIGHTS)
                parts = [
                    sleeve(
                        raw.loc[dates, s],
                        opens.loc[dates, s],
                        close.loc[dates, s],
                        wanted.loc[dates, s],
                        CAPITAL * weight,
                        costs,
                    )
                    for s, weight in weights.items()
                ]
                equity = np.sum([part[0] for part in parts], axis=0)
                cagr, sharpe, dd = scores[window, costs, name] = summarize(equity)
                fills, fees = sum(part[1] for part in parts), sum(part[2] for part in parts)
                print(
                    f"{costs}x {name:8s} Rs {equity[-1]:9,.0f}  CAGR {cagr:6.1%}  Sharpe {sharpe:4.2f}  DD {dd:6.1%}  fills {fills:3d}  fees Rs {fees:,.0f}"
                )

    def beats_mix(window, costs, metrics):
        trend, mix = scores[window, costs, "trend10"], scores[window, costs, "mix"]
        return all(trend[i] > mix[i] for i in metrics)

    full_pass = all(beats_mix("full", costs, (0, 1, 2)) for costs in (1, 2))
    subperiod_pass = all(beats_mix(window, 1, (1, 2)) for window in ("early", "middle", "recent"))
    print(f"Shadow-trial gate passed: {full_pass and subperiod_pass}")


if __name__ == "__main__":
    main()
