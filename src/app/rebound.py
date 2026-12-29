"""Market Rebound paper account. Process completed sessions using daily candles."""

import fcntl
import json
import logging
import sqlite3
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd
from sqlalchemy import select, text

from src.data.india import IST, IndiaClock
from src.data.rebound_daily import DailyFeed, volatility
from src.database import ControlFlag, PaperAccountRecord, PaperPositionRecord, PaperTradeRecord, make_session_factory
from src.engine.costs import SLIPPAGE, india_delivery_fees
from src.engine.rebound_signal import liquid_peers, setup

log = logging.getLogger(__name__)

NAME = "Market Rebound"
CAPITAL, TICKET, HOLD_SESSIONS = 25_000.0, 5_000.0, 20
ACTIVATION = "2026-12-29"
STRATEGY = "Confirmed Rebound · liquid 500"
STATE_KEY = "rebound_state"
ROOT = Path(__file__).resolve().parents[2]


def apply_session(session, account, state, day, open_prices, close_prices, candidates):
    """Save the session's opening fills, close mark and next-open signal together."""
    time = datetime.combine(day.date(), datetime.min.time(), tzinfo=IST) + timedelta(hours=9, minutes=15)
    positions = list(session.scalars(select(PaperPositionRecord)))
    stopping = state.get("stop_pending", False)
    if positions:
        state["held_sessions"] += 1
        remaining = []
        for pos in positions:
            price = open_prices.get(pos.symbol)
            if (
                (not stopping and state["held_sessions"] < HOLD_SESSIONS)
                or pd.isna(price)
                or not 0.5 < price / pos.avg_price < 1.8
            ):
                remaining.append(pos)
                continue
            sale = price * (1 - SLIPPAGE)
            proceeds = pos.qty * sale
            principal = pos.qty * pos.avg_price
            sell_fee = india_delivery_fees("SELL", proceeds)
            fees = sell_fee + india_delivery_fees("BUY", principal)
            account.cash += proceeds - sell_fee
            session.add(
                PaperTradeRecord(
                    symbol=pos.symbol,
                    qty=pos.qty,
                    entry_price=pos.avg_price,
                    exit_price=sale,
                    opened_at=pos.opened_at,
                    closed_at=time,
                    reason="BASKET_STOP" if stopping else "TIME",
                    fees=fees,
                    net_pnl=proceeds - principal - fees,
                )
            )
            session.delete(pos)
        positions = remaining
    elif state["pending"]:
        for symbol in state["pending"]:
            price = open_prices.get(symbol)
            if pd.isna(price) or price <= 0:
                continue
            buy = price * (1 + SLIPPAGE)
            qty = int(min(account.cash, TICKET) / (buy + india_delivery_fees("BUY", buy)))
            if qty > 0:
                value = qty * buy
                account.cash -= value + india_delivery_fees("BUY", value)
                pos = PaperPositionRecord(
                    symbol=symbol, qty=qty, avg_price=buy, stop=0, target=float("inf"), opened_at=time, last_checked=time
                )
                session.add(pos)
                positions.append(pos)
        state["held_sessions"] = 0
    state["pending"] = [] if positions else candidates
    account.day = day.date().isoformat()
    marks = state.setdefault("marks", {})
    state["marks"] = {
        pos.symbol: float(close_prices[pos.symbol])
        if pd.notna(close_prices.get(pos.symbol))
        else marks.get(pos.symbol, pos.avg_price)
        for pos in positions
    }
    marked = sum(pos.qty * state["marks"][pos.symbol] for pos in positions)
    principal = sum(pos.qty * pos.avg_price for pos in positions)
    state["stop_pending"] = bool(positions and (stopping or marked <= 0.95 * principal))
    account.last_mark = account.cash + marked


def update(market, vix, sectors, sessions, feed):
    for day in market.loc[ACTIVATION:].index:
        label = day.date().isoformat()
        with sessions() as session:
            account = session.get(PaperAccountRecord, 1)
            if account and account.day and label <= account.day:
                continue
            checkpoint = session.get(ControlFlag, STATE_KEY)
            state = json.loads(checkpoint.value) if checkpoint else {"pending": [], "held_sessions": 0}
            held = list(session.scalars(select(PaperPositionRecord.symbol)))
        history = market.loc[:day]
        quotes = {s: feed.bars(s, day).loc[day] for s in held or state["pending"]}
        opens = {s: q.Open for s, q in quotes.items()}
        closes = {s: q.Close for s, q in quotes.items()}
        confirmed = state.pop("watch", []) if history.iloc[-1] > history.iloc[-2] else []
        watch = []
        if setup(history, vix):
            window = history.tail(20)
            watch = liquid_peers(*feed.panels(window.index, sectors), sectors, window)
        with sessions.begin() as session:
            session.execute(text("BEGIN IMMEDIATE"))
            account = session.get(PaperAccountRecord, 1)
            if account is None:
                account = PaperAccountRecord(id=1, cash=CAPITAL, initial_cash=CAPITAL, last_mark=CAPITAL)
                session.add(account)
            if account.day and label <= account.day:
                continue
            apply_session(session, account, state, day, opens, closes, confirmed)
            state["watch"] = watch
            state["strategy"] = STRATEGY
            session.merge(ControlFlag(key=STATE_KEY, value=json.dumps(state)))


def run(refresh=False):
    with (ROOT / "research_cache/rebound.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        sessions = make_session_factory(f"sqlite:///{ROOT / 'rebound.db'}")
        now = datetime.now(IST)
        end = pd.Timestamp(IndiaClock().last_completed_session(now))
        feed = DailyFeed(refresh)
        market = feed.bars("NIFTYBEES", end).Close
        if market.empty or market.index[-1] != end or len(market) < 20:
            raise RuntimeError(f"Benchmark incomplete through {end.date()}, retry required")
        prior = pd.read_pickle(ROOT / "research_cache/angel_daily_etf/NIFTYBEES.pkl").Close
        market = market.combine_first(prior.loc[:end]).sort_index()
        calendar = IndiaClock().cal
        if end.date() <= calendar.last_session.date():
            expected = (
                calendar.sessions_in_range(max(pd.Timestamp(ACTIVATION), end - pd.Timedelta(days=60)), end)
                if end >= pd.Timestamp(ACTIVATION)
                else []
            )
            if any(pd.Timestamp(d.date()) not in market.index for d in expected):
                raise RuntimeError("Missing benchmark sessions, retry required")
        sectors = json.loads((ROOT / "research_cache/sectors.json").read_text())
        vix = volatility(refresh, market.index[-2])
        update(market, vix, sectors, sessions, feed)
        log.info(
            "%s: benchmark through %s, prior five %.2f%%, session %.2f%%",
            STRATEGY,
            end.date(),
            100 * (market.iloc[-2] / market.iloc[-7] - 1),
            100 * (market.iloc[-1] / market.iloc[-2] - 1),
        )
        report()


def status():
    path = ROOT / "rebound.db"
    if not path.exists():
        return f"{NAME} · Paper account has not been initialized."
    with sqlite3.connect(path.as_uri() + "?mode=ro", uri=True) as connection:
        cash, equity, day = connection.execute("SELECT cash, last_mark, day FROM paper_account WHERE id=1").fetchone()
        state = json.loads(connection.execute("SELECT value FROM control_flags WHERE key=?", (STATE_KEY,)).fetchone()[0])
        positions = connection.execute("SELECT symbol, qty, avg_price FROM paper_positions ORDER BY symbol").fetchall()
        trades = connection.execute("SELECT count(*), coalesce(sum(net_pnl),0) FROM paper_trades").fetchone()
        recent = connection.execute(
            "SELECT symbol, qty, substr(closed_at,1,10), net_pnl FROM paper_trades ORDER BY id DESC LIMIT 10"
        ).fetchall()
    lines = [
        f"{NAME} · Paper account | cash ₹{cash:,.2f} | equity ₹{equity:,.2f}",
        f"Through {day or 'no complete session yet'} | closed trades {trades[0]} | realized net ₹{trades[1]:,.2f}",
    ]
    lines.append(f"Strategy: {STRATEGY} from {ACTIVATION}")
    if state.get("watch"):
        lines.append("Awaiting a second positive session: " + ", ".join(state["watch"]))
    if state.get("stop_pending"):
        lines.append("Basket stop triggered, exit at next available open")
    if state["pending"]:
        lines.append("Pending next open: " + ", ".join(state["pending"]))
    lines.extend(f"OPEN {symbol} × {qty} at ₹{price:,.2f}" for symbol, qty, price in positions)
    lines.extend(f"CLOSED {closed} {symbol} × {qty} · net ₹{pnl:,.2f}" for symbol, qty, closed, pnl in recent)
    return "\n".join(lines)


def report():
    print(status())
