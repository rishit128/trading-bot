"""Pre-fill risk checks for long intraday paper entries, using the broker's actual quote and ledger."""

import math
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Callable, Iterable

import pandas as pd

from src.database import PaperPositionRecord
from src.engine.enums import Action

MAX_QUOTE_AGE = timedelta(minutes=10)


class EntryRefused(ValueError):
    """A deliberate skip, distinct from an order or feed failure."""


class QuoteRefused(EntryRefused):
    """Missing, stale or unusable market data."""


def _utc(t: datetime) -> datetime:
    return t.replace(tzinfo=timezone.utc) if t.tzinfo is None else t.astimezone(timezone.utc)


@dataclass(frozen=True)
class IntradayLimits:
    signal_bar: datetime
    equity: float
    position_pct: float
    risk_pct: float
    daily_loss_pct: float
    minimum: float = 0.0

    def quantity(
        self,
        requested: int,
        fill: float,
        stop: float,
        target: float,
        bar: datetime | None,
        now: datetime,
        cash: float,
        day_start: float | None,
        positions: Iterable[PaperPositionRecord],
        fees: Callable[[str, float], float],
        slippage: float,
    ) -> int:
        """Only reduce the proposed order. Project all open stops from cash, which already includes realised P&L and buy fees."""
        if bar is None or pd.isna(bar):
            raise QuoteRefused("missing quote timestamp")
        age = _utc(now) - _utc(bar)
        if age < timedelta(0) or age > MAX_QUOTE_AGE:
            raise QuoteRefused(f"invalid quote time (bar started {age.total_seconds() / 60:.0f} minutes ago)")
        if _utc(bar) < _utc(self.signal_bar):
            raise QuoteRefused("quote predates the signal bar")
        if not math.isfinite(fill) or fill <= 0:
            raise QuoteRefused("invalid quote price")
        if not 0 < stop < fill < target or fill / (1 + slippage) <= stop:
            raise EntryRefused("quote or fill outside stop and target")
        if not day_start or day_start <= 0:
            raise EntryRefused("missing start-of-day equity")

        def proceeds(shares: int, level: float) -> float:
            gross = shares * level * (1 - slippage)
            return gross - fees(Action.SELL, gross)

        floor = day_start * (1 - self.daily_loss_pct)
        remaining = cash + sum(proceeds(p.qty, p.stop) for p in positions) - floor
        budget = min(self.equity * self.risk_pct, remaining)
        if not math.isfinite(budget) or budget <= 0:
            raise EntryRefused("daily risk budget exhausted by realised losses and open stops")

        # Whole shares, with fees evaluated at the actual order value on each side.
        lo, hi = 0, min(requested, int(self.equity * self.position_pct / fill))
        while lo < hi:
            n = (lo + hi + 1) // 2
            value = n * fill
            cost = value + fees(Action.BUY, value)
            if cost <= cash and cost - proceeds(n, stop) <= budget + 1e-8:
                lo = n
            else:
                hi = n - 1
        if not lo:
            raise EntryRefused(f"one share exceeds cash, position cap or remaining risk budget (Rs {budget:,.2f})")
        if lo * fill < self.minimum:
            raise EntryRefused(f"position Rs {lo * fill:,.0f} is under the Rs {self.minimum:,.0f} minimum")
        return lo
