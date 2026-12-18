"""REAL money at Angel One, for the SWING account only. Two parts, each behind its own .env flag (both off by default):

REAL_TRADING=on  -> the mirror. After every swing cycle Angel One is made to hold a fixed fraction of what the swing PAPER
    account holds: REAL_BUDGET / the paper account's capital (Rs 20,000 / Rs 50,000 = 0.4), so each real position is the same
    share of REAL_BUDGET as the paper one is of the paper account. Shares are paper shares x that ratio, rounded to the
    nearest whole share (none: the stock is skipped and told). A stock the paper account bought today is bought for real,
    a change in its shares is copied, and when the paper account sells it (trend exit, stop, house exit, /sell) the real
    shares are sold. The core sleeve's index ETFs are followed whenever held; a stock the paper account opened before
    today, while the mirror was not following it, is never bought. The money in real positions (at cost) never exceeds
    REAL_BUDGET, whatever else the Angel One account holds.

REAL_TEST=on     -> a one-off manual test of the order path: /real_test SYMBOL buys REAL_TEST_MAX rupees' worth (1 share or
    more) and /real_test_sell SYMBOL sells it. Each shows the order first and is placed only when sent again within 5
    minutes; one test buy a day. Test shares are recorded apart and are never touched by the mirror.

Safety, all checked in code before an order is sent:
  * only the swing bot builds this (no other account imports src.real: a test checks), and only when it places paper orders;
  * LIMIT orders only (SEBI forbids market orders from an API), DELIVERY only, 0.5% through the live price;
  * buys need the market open, room under REAL_BUDGET, Angel One's cash for the order and its charges, no /real_stop, the
    swing account not paused;
    sells (following the paper account out) are never blocked, and never exceed the shares Angel One reports;
  * one attempt per stock, side and day: a refused or unfilled order is told on Telegram, not retried in a loop;
  * each order is written to real.db before it is sent, with a unique tag, and cancelled if not filled in a minute;
  * a failure is logged and sent to Telegram and never stops or changes the paper account; no key or token is logged;
  * Angel One itself accepts API orders only from the account's registered static IP.
"""

import logging
import secrets
import time
from datetime import datetime, timezone
from typing import Callable, Dict, Iterable, Optional

from sqlalchemy import select

from src.data.india import IST
from src.database import RealOrderRecord
from src.real.orders import AngelOrders, to_tick

log = logging.getLogger(__name__)

STOP_FLAG = "real_stopped"
PRODUCT = "DELIVERY"
BUFFER = 0.005  # the limit this far through the live price, so a liquid stock fills at once
CONFIRM_WINDOW_S = 300
SWING, TEST = "swing", "test"
HELP = {
    "/real_status": "REAL money (swing only): Angel One cash, the flags, what is held for real and the last orders",
    "/real_stop": "REAL money: stop new real buys (real sells still follow the swing account)",
    "/real_resume": "REAL money: allow new real buys again",
}
TEST_HELP = {
    "/real_test": "REAL money test: /real_test SYMBOL buys about REAL_TEST_MAX rupees' worth (send twice to place)",
    "/real_test_sell": "REAL money test: /real_test_sell SYMBOL sells the test shares (send twice to place)",
}


class RealMirror:
    def __init__(
        self,
        orders: AngelOrders,
        sessions,
        control,
        holdings_fn: Callable[[], Iterable[dict]],
        is_open: Callable[[], bool],
        today: Callable[[], str],
        active: bool,
        test_enabled: bool = False,
        test_max: float = 100.0,
        budget: float = 20_000.0,
        paper_capital: Callable[[], float] = lambda: 50_000.0,
        core: Iterable[str] = (),
        notify: Callable[[str], object] = lambda _m: None,
        clock: Callable[[], float] = time.monotonic,
    ):
        self.orders, self.sessions, self.control, self.holdings_fn = orders, sessions, control, holdings_fn
        self.is_open, self.today, self.notify, self.clock = is_open, today, notify, clock
        self.active, self.test_enabled, self.test_max = active, test_enabled, test_max
        self.budget, self.paper_capital, self.core = budget, paper_capital, frozenset(core)
        self._armed: Dict[str, float] = {}  # a previewed test order -> when

    # ------------------------------------------------------------------ state from real.db
    def held(self, source: str = SWING) -> Dict[str, int]:
        """Shares bought for real and not yet sold, by stock (filled quantities), for the mirror or the test."""
        out: Dict[str, int] = {}
        with self.sessions() as s:
            rows = s.execute(
                select(RealOrderRecord.side, RealOrderRecord.symbol, RealOrderRecord.filled_qty).where(
                    RealOrderRecord.source == source
                )
            )
            for side, sym, q in rows:
                out[sym] = out.get(sym, 0) + (q if side == "BUY" else -q)
        return {k: v for k, v in out.items() if v > 0}

    def cost(self, source: str = SWING) -> float:
        """Money in the real positions at cost: each held share at its stock's average filled buy price."""
        bought: Dict[str, list] = {}
        with self.sessions() as s:
            rows = s.execute(
                select(RealOrderRecord.symbol, RealOrderRecord.filled_qty, RealOrderRecord.fill_price).where(
                    RealOrderRecord.source == source, RealOrderRecord.side == "BUY", RealOrderRecord.filled_qty > 0
                )
            )
            for sym, q, price in rows:
                b = bought.setdefault(sym, [0, 0.0])
                b[0], b[1] = b[0] + q, b[1] + q * (price or 0.0)
        return sum(q * bought[s][1] / bought[s][0] for s, q in self.held(source).items() if bought.get(s, [0])[0])

    def ratio(self) -> float:
        """Real shares per paper share: REAL_BUDGET over the paper account's capital (its initial cash, raised with it)."""
        capital = float(self.paper_capital() or 0.0)
        return self.budget / capital if capital > 0 else 0.0

    def target(self, paper_qty: int) -> int:
        """Real shares for a paper holding: paper shares x the ratio, to the nearest whole share."""
        return int(paper_qty * self.ratio() + 0.5)

    def _tried_today(self, symbol: Optional[str], side: str, source: str) -> bool:
        start = datetime.fromisoformat(f"{self.today()}T00:00:00+05:30").astimezone(timezone.utc)
        q = select(RealOrderRecord.id).where(
            RealOrderRecord.side == side, RealOrderRecord.source == source, RealOrderRecord.created_at >= start
        )
        if symbol is not None:
            q = q.where(RealOrderRecord.symbol == symbol)
        with self.sessions() as s:
            return s.scalar(q) is not None

    def _stopped(self) -> bool:
        return self.control.get_flag(STOP_FLAG) == "1"

    def _buys_blocked(self) -> Optional[str]:
        if self._stopped():
            return "/real_stop is in force"
        if self.control.is_paused():
            return "the swing account is paused"
        return None

    def _opened_today(self, h: dict) -> bool:
        opened = h.get("opened_at")
        return opened is not None and opened.astimezone(IST).date().isoformat() == self.today()

    # ------------------------------------------------------------------ the mirror, after each swing cycle
    def sync(self) -> None:
        """Make the real swing holdings the paper account's times the ratio. Never raises."""
        if not self.active or not self.is_open():
            return
        try:
            paper = {h["symbol"]: h for h in self.holdings_fn()}
            held = self.held(SWING)
            followed = set(held) | {s for s, h in paper.items() if s in self.core or self._opened_today(h)}
            want = {s: self.target(int(paper[s]["qty"])) if s in paper else 0 for s in followed}
            for symbol in sorted(followed):  # sells first frees the cash the buys need
                gap = want[symbol] - held.get(symbol, 0)
                if gap < 0 and not self._tried_today(symbol, "SELL", SWING):
                    self._sell(symbol, -gap, SWING)
            blocked = self._buys_blocked()
            for symbol in sorted(followed):
                gap = want[symbol] - held.get(symbol, 0)
                if symbol in paper and want[symbol] == 0 and not held.get(symbol) and not self._tried_today(symbol, "BUY", SWING):
                    self._record(symbol, "BUY", 0, 0.0, 0.0, None, SWING, "SKIPPED", "under one share at the ratio")
                    self.notify(
                        f"[REAL] {symbol} not bought: {paper[symbol]['qty']} paper shares x {self.ratio():.2f} is under one share."
                    )
                    continue
                if gap <= 0 or self._tried_today(symbol, "BUY", SWING):
                    continue
                if blocked:
                    log.info("real buy of %s not sent: %s", symbol, blocked)
                    continue
                self._buy(symbol, gap, SWING)
        except Exception as e:  # never raised into the swing loop
            log.warning("real mirror failed: %s: %s", type(e).__name__, e)
            self.notify(f"[REAL] the Angel One check failed: {type(e).__name__}: {str(e)[:200]}. Paper trading is unaffected.")

    def _buy(self, symbol: str, qty: int, source: str) -> str:
        ltp = self.orders.ltp(symbol)
        limit = to_tick(ltp * (1 + BUFFER), "BUY")
        if source == SWING:
            room = self.budget - self.cost(SWING)
            if qty * limit > room:
                qty = int(room // limit)
                if qty < 1:
                    self._record(symbol, "BUY", 0, limit, ltp, None, source, "SKIPPED", f"REAL_BUDGET room {room:.2f}")
                    text = f"[REAL] {symbol} not bought: Rs {room:,.0f} of REAL_BUDGET (Rs {self.budget:,.0f}) is left, one share is Rs {limit:,.2f}."
                    self.notify(text)
                    return text
        charges = self.orders.charges(symbol, "BUY", qty, limit, PRODUCT)
        cash, need = self.orders.funds(), qty * limit + (charges or 0.0)
        if cash < need:
            self._record(symbol, "BUY", qty, limit, ltp, charges, source, "SKIPPED", f"cash {cash:.2f} < {need:.2f}")
            text = f"[REAL] {symbol} x{qty} not bought: Angel One shows Rs {cash:,.2f} cash, the order needs Rs {need:,.2f}."
            self.notify(text)
            return text
        return self._send(symbol, "BUY", qty, limit, ltp, charges, source)

    def _sell(self, symbol: str, qty: int, source: str) -> str:
        other = self.held(TEST if source == SWING else SWING).get(symbol, 0)  # never sell the other part's shares
        qty = min(qty, self.orders.broker_qty(symbol) - other)
        if qty < 1:
            self._record(symbol, "SELL", 0, 0.0, 0.0, None, source, "SKIPPED", "Angel One shows no shares")
            text = f"[REAL] {symbol}: nothing sold, Angel One shows no {symbol} shares to sell. Check the app."
            self.notify(text)
            return text
        ltp = self.orders.ltp(symbol)
        limit = to_tick(ltp * (1 - BUFFER), "SELL")
        return self._send(symbol, "SELL", qty, limit, ltp, self.orders.charges(symbol, "SELL", qty, limit, PRODUCT), source)

    # ------------------------------------------------------------------ sending and recording
    def _record(self, symbol, side, qty, limit, ltp, charges, source, status="PENDING", message=None) -> RealOrderRecord:
        with self.sessions() as s:
            row = RealOrderRecord(
                tag=f"{source[:2]}{secrets.token_hex(6)}", source=source, symbol=symbol, side=side, product=PRODUCT,
                qty=qty, limit_price=limit, ltp_at_send=ltp, charges_estimate=charges, status=status, message=message,
            )  # fmt: skip
            s.add(row)
            s.commit()
            s.refresh(row)
            s.expunge(row)
            return row

    def _send(self, symbol, side, qty, limit, ltp, charges, source) -> str:
        row = self._record(symbol, side, qty, limit, ltp, charges, source)  # written BEFORE the order goes out
        try:
            order_id = self.orders.place_limit(symbol, side, qty, limit, PRODUCT, row.tag)
        except Exception as e:
            self._update(row.id, status="REJECTED", message=str(e)[:500])
            text = f"[REAL] {side} {qty} {symbol} NOT placed: {str(e)[:300]}"
            self.notify(text)
            return text
        self._update(row.id, status="SENT", broker_order_id=order_id)
        state = self.orders.wait(order_id)
        if not state.final:
            try:
                self.orders.cancel(order_id)
                state = self.orders.wait(order_id, timeout_s=10)
            except Exception as e:
                log.warning("cancel of real order %s failed: %s", order_id, e)
        status = {"complete": "FILLED", "rejected": "REJECTED", "cancelled": "CANCELLED"}.get(state.status, "SENT")
        if status == "CANCELLED" and state.filled_qty:
            status = "PARTIAL"
        self._update(row.id, status=status, filled_qty=state.filled_qty, fill_price=state.avg_price, message=state.text[:500])
        log.info(
            "REAL %s %s %d %s: %s, filled %d at %s (order %s)",
            source,
            side,
            qty,
            symbol,
            status,
            state.filled_qty,
            state.avg_price,
            order_id,
        )
        why = "following the swing account" if source == SWING else "test order"
        if state.filled_qty and state.avg_price:
            text = (
                f"[REAL] {status}: {side} {state.filled_qty} {symbol} at Rs {state.avg_price:,.2f} (live was Rs {ltp:,.2f}), "
                f"{why}. Angel One order {order_id}."
            )
        else:
            text = f"[REAL] {side} {qty} {symbol} ({why}): {status}. Angel One says: {state.text or 'nothing'} (order {order_id})"
        self.notify(text)
        return text

    def _update(self, row_id: int, **fields) -> None:
        with self.sessions() as s:
            row = s.get(RealOrderRecord, row_id)
            for k, v in fields.items():
                setattr(row, k, v)
            row.updated_at = datetime.now(timezone.utc)
            s.commit()

    # ------------------------------------------------------------------ the manual test (REAL_TEST=on)
    def test_command(self, text: str) -> str:
        words = (text or "").split()
        cmd = words[0].split("@")[0].lower() if words else ""
        symbol = words[1].upper() if len(words) > 1 else ""
        side = "SELL" if cmd == "/real_test_sell" else "BUY"
        if not self.test_enabled:
            return "The real test is off (REAL_TEST=off in .env)."
        if not symbol:
            return f"Usage: {cmd} SYMBOL (for example {cmd} NHPC)"
        if not self.is_open():
            return "The market is closed: real orders only between 09:15 and 15:30 on a trading day."
        if side == "BUY" and self._stopped():
            return "Real buys are stopped (/real_stop). Send /real_resume to allow them."
        if side == "BUY" and self._tried_today(None, "BUY", TEST):
            return "Today's one test buy is used up."
        try:
            ltp = self.orders.ltp(symbol)
            limit = to_tick(ltp * (1 + BUFFER) if side == "BUY" else ltp * (1 - BUFFER), side)
            if side == "BUY":
                qty = int(self.test_max // limit)
                if qty < 1:
                    return f"One {symbol} share at Rs {limit:,.2f} is over REAL_TEST_MAX (Rs {self.test_max:,.0f}): pick a cheaper stock."
            else:
                qty = self.held(TEST).get(symbol, 0)
                if qty < 1:
                    return f"No {symbol} test shares to sell."
            key = f"{side} {symbol}"
            armed = self._armed.pop(key, None)
            if armed is None or self.clock() - armed > CONFIRM_WINDOW_S:
                self._armed[key] = self.clock()
                charges = self.orders.charges(symbol, side, qty, limit, PRODUCT)
                cost = f"Rs {charges:,.2f}" if charges is not None else "not available"
                return (
                    f"REAL MONEY TEST: {side} {qty} {symbol} at a LIMIT of Rs {limit:,.2f} (live Rs {ltp:,.2f}), {PRODUCT}, "
                    f"value Rs {qty * limit:,.2f}, charges about {cost}.\nSend {cmd} {symbol} again within 5 minutes to place it."
                )
            return self._buy(symbol, qty, TEST) if side == "BUY" else self._sell(symbol, qty, TEST)
        except Exception as e:
            log.warning("real test %s failed: %s: %s", cmd, type(e).__name__, e)
            return f"{cmd} failed: {type(e).__name__}: {str(e)[:300]}"

    # ------------------------------------------------------------------ Telegram
    def stop(self) -> str:
        self.control.set_flag(STOP_FLAG, "1")
        self._armed.clear()
        return "REAL buys STOPPED until /real_resume. Real swing shares still follow the paper account out when it sells."

    def resume(self) -> str:
        self.control.set_flag(STOP_FLAG, "0")
        return "Real buys allowed again."

    def status(self) -> str:
        lines = [
            f"REAL money, swing account only. Mirror (REAL_TRADING): {'ON' if self.active else 'OFF'}; "
            f"test (REAL_TEST): {'ON' if self.test_enabled else 'OFF'}{'; buys STOPPED' if self._stopped() else ''}",
            f"Budget Rs {self.budget:,.0f}, in use Rs {self.cost(SWING):,.0f} at cost; real shares = paper shares x {self.ratio():.2f}",
        ]
        try:
            lines.append(f"Angel One cash available: Rs {self.orders.funds():,.2f}")
        except Exception as e:
            lines.append(f"Angel One cash: not read ({type(e).__name__})")
        for name, source in (("Swing held for real", SWING), ("Test shares", TEST)):
            held = self.held(source)
            lines.append(f"{name}: " + (", ".join(f"{s} x{q}" for s, q in held.items()) or "nothing"))
        with self.sessions() as s:
            rows = s.scalars(select(RealOrderRecord).order_by(RealOrderRecord.id.desc()).limit(8)).all()
        for r in rows:
            fill = f", filled {r.filled_qty} at Rs {r.fill_price:,.2f}" if r.fill_price else ""
            lines.append(f"{r.created_at:%d %b %H:%M} {r.source} {r.side} {r.qty} {r.symbol}: {r.status}{fill}")
        return "\n".join(lines)
