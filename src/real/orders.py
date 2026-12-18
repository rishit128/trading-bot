"""Angel One's order calls for REAL money (SmartAPI), wrapped so every answer is checked and nothing secret is logged.

Only LIMIT orders: SEBI's retail-algo rules (in force with Angel One since 2026-04-01) forbid market and IOC orders from an API,
and a limit caps the price paid. Angel One accepts API orders only from the account's registered static IP: an order from
another address comes back rejected, and its reason is returned as the broker wrote it."""

import logging
import math
import time
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional

log = logging.getLogger(__name__)

TICK = 0.05  # NSE's price step for cash stocks
FINAL = {"complete", "rejected", "cancelled"}
PRODUCTS = {"DELIVERY"}  # swing only: real orders are delivery (CNC), never intraday


def to_tick(price: float, side: str) -> float:
    """`price` moved onto the exchange's 0.05 grid: up for a buy (so the limit is not below what was meant), down for a sell."""
    steps = round(price / TICK, 6)  # 79.60 / 0.05 is 1591.9999999 in floating point: round before taking the floor or ceiling
    return round((math.ceil(steps) if side == "BUY" else math.floor(steps)) * TICK, 2)


@dataclass(frozen=True)
class OrderState:
    order_id: str
    status: str  # the broker's: open, complete, rejected, cancelled, ... ("unknown" when the order book does not list it)
    filled_qty: int
    avg_price: Optional[float]
    text: str  # the broker's message (a rejection's reason)

    @property
    def final(self) -> bool:
        return self.status in FINAL


class AngelOrders:
    """`api_fn()` returns a logged-in SmartConnect (src.data.angel.AngelSession.api); `tokens` maps a symbol to its NSE -EQ
    token."""

    def __init__(self, api_fn: Callable[[], Any], tokens: Callable[[], Dict[str, str]], sleep=time.sleep):
        self.api_fn, self.tokens, self.sleep = api_fn, tokens, sleep

    def token(self, symbol: str) -> str:
        token = self.tokens().get(symbol)
        if not token:
            raise ValueError(f"{symbol} is not an NSE cash stock in Angel One's list")
        return token

    def ltp(self, symbol: str) -> float:
        reply = self.api_fn().ltpData("NSE", f"{symbol}-EQ", self.token(symbol)) or {}
        price = (reply.get("data") or {}).get("ltp")
        if not price:
            raise RuntimeError(f"no live price for {symbol}: {reply.get('message')}")
        return float(price)

    def funds(self) -> float:
        """Cash available to trade (rupees)."""
        reply = self.api_fn().rmsLimit() or {}
        data = reply.get("data") or {}
        if not reply.get("status") or data.get("availablecash") is None:
            raise RuntimeError(f"funds not read: {reply.get('message')}")
        return float(data["availablecash"])

    def charges(self, symbol: str, side: str, qty: int, price: float, product: str) -> Optional[float]:
        """Angel One's own estimate of one order's charges (brokerage, taxes, fees; NOT the depository charge on a delivery
        sell from the demat), or None when it does not answer."""
        order = {
            "product_type": product, "transaction_type": side, "quantity": str(qty), "price": f"{price:.2f}",
            "exchange": "NSE", "symbol_name": symbol, "token": self.token(symbol),
        }  # fmt: skip
        try:
            reply = self.api_fn().estimateCharges({"orders": [order]}) or {}
            total = ((reply.get("data") or {}).get("summary") or {}).get("total_charges")
            return float(total) if total is not None else None
        except Exception as e:
            log.warning("charge estimate failed for %s: %s", symbol, type(e).__name__)
            return None

    def place_limit(self, symbol: str, side: str, qty: int, price: float, product: str, tag: str) -> str:
        """Send one LIMIT order; returns the broker's order id. Raises with the broker's message when it is refused."""
        if side not in ("BUY", "SELL") or product not in PRODUCTS or qty < 1 or price <= 0:
            raise ValueError(f"bad order: {side} {qty} {symbol} at {price} {product}")
        params = {
            "variety": "NORMAL", "tradingsymbol": f"{symbol}-EQ", "symboltoken": self.token(symbol), "transactiontype": side,
            "exchange": "NSE", "ordertype": "LIMIT", "producttype": product, "duration": "DAY", "price": f"{price:.2f}",
            "quantity": str(qty), "ordertag": tag,
        }  # fmt: skip
        reply = self.api_fn().placeOrderFullResponse(params) or {}
        order_id = (reply.get("data") or {}).get("orderid") if reply.get("status") else None
        if not order_id:
            raise RuntimeError(
                f"Angel One refused the order: {reply.get('message') or 'no answer'} ({reply.get('errorcode', '')})"
            )
        return str(order_id)

    def state(self, order_id: str) -> OrderState:
        reply = self.api_fn().orderBook() or {}
        rows: List[dict] = reply.get("data") or []
        row = next((r for r in rows if str(r.get("orderid")) == order_id), None)
        if row is None:
            return OrderState(order_id, "unknown", 0, None, str(reply.get("message") or ""))
        avg = float(row.get("averageprice") or 0) or None
        return OrderState(
            order_id,
            str(row.get("status") or "unknown").lower(),
            int(float(row.get("filledshares") or 0)),
            avg,
            str(row.get("text") or ""),
        )

    def wait(self, order_id: str, timeout_s: float = 60.0, every_s: float = 2.0) -> OrderState:
        """Poll the order book until the order is final or `timeout_s` passes (the last state is returned either way)."""
        waited, last = 0.0, self.state(order_id)
        while not last.final and waited < timeout_s:
            self.sleep(every_s)
            waited += every_s
            last = self.state(order_id)
        return last

    def _read(self, call: Callable[[], Any], tries: int = 3) -> dict:
        """One read-only broker call, retried after a pause when Angel One's rate limit answers with plain text (its holdings
        and positions calls allow about one a second)."""
        for attempt in range(tries):
            try:
                return call() or {}
            except Exception as e:
                if attempt == tries - 1:
                    raise
                log.info("Angel One read retried after %s", type(e).__name__)
                self.sleep(1.5)
        return {}

    def broker_qty(self, symbol: str) -> int:
        """Shares of `symbol` the Angel One account really has: demat holdings (settled and T1) plus today's delivery buys
        less today's delivery sells. Raises when either list cannot be read, so a sell is never sized on a guess."""
        api, name = self.api_fn(), f"{symbol}-EQ"
        held_reply, pos_reply = self._read(api.holding), self._read(api.position)
        if not held_reply.get("status") or not pos_reply.get("status"):
            raise RuntimeError(f"holdings not read: {held_reply.get('message') or pos_reply.get('message')}")
        qty = sum(
            int(float(h.get("quantity") or 0)) + int(float(h.get("t1quantity") or 0))
            for h in held_reply.get("data") or []
            if h.get("tradingsymbol") == name
        )
        qty += sum(
            int(float(p.get("netqty") or 0))
            for p in pos_reply.get("data") or []
            if p.get("tradingsymbol") == name and str(p.get("producttype", "")).upper() == "DELIVERY"
        )
        return max(qty, 0)

    def cancel(self, order_id: str) -> None:
        reply = self.api_fn().cancelOrder(order_id, "NORMAL") or {}
        if not reply.get("status"):
            raise RuntimeError(f"cancel refused: {reply.get('message')}")
