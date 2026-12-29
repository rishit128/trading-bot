"""Market Rebound paper account. Process completed sessions using archived opens."""

import json
import logging
import sqlite3
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd
from sqlalchemy import select, text

from src.data.india import IST
from src.data.market_data import fetch_daily_bars
from src.database import ControlFlag, PaperAccountRecord, PaperPositionRecord, PaperTradeRecord, make_session_factory
from src.engine.costs import SLIPPAGE, india_delivery_fees
from src.engine.rebound_signal import select_baskets

log = logging.getLogger(__name__)

NAME = "Market Rebound"
CAPITAL, TICKET, HOLD_SESSIONS = 25_000.0, 5_000.0, 20
ACTIVATION = "2026-12-24"
STATE_KEY = "rebound_state"
ROOT = Path(__file__).resolve().parents[2]


def benchmark(refresh):
    path = ROOT / "research_cache/angel_daily_etf/NIFTYBEES.pkl"
    cached = pd.read_pickle(path).Close if path.exists() else pd.Series(dtype=float)
    if refresh:
        try:
            fresh = fetch_daily_bars("NIFTYBEES", suffix=".NS", period="3mo", timeout=8)
        except Exception:
            log.warning("Market Rebound benchmark refresh failed", exc_info=True)
        else:
            if fresh is not None:
                cached = fresh.Close.combine_first(cached)
    cached.index = pd.DatetimeIndex(cached.index).tz_localize(None).normalize()
    return cached.sort_index()


def archive(days, sectors):
    uri = (ROOT / "intraday.db").as_uri() + "?mode=ro"
    start = (pd.Timestamp(ACTIVATION) - pd.Timedelta(days=45)).date().isoformat()
    with sqlite3.connect(uri, uri=True) as connection:
        rows = pd.read_sql_query(
            """SELECT day, symbol, min(ts) AS first, max(ts) AS last,
                      count(*) AS bars, sum(volume) AS volume
               FROM intraday_bars WHERE day >= ? AND day <= ?
               GROUP BY day, symbol""",
            connection,
            params=(start, days[-1].date().isoformat()),
        )
        complete = rows[
            rows["first"].str.slice(11, 16).eq("03:45") & rows["last"].str.slice(11, 16).eq("09:55") & rows.bars.eq(75)
        ]
        complete = complete[complete.symbol.isin(sectors)].copy()
        quotes = [
            (
                connection.execute("SELECT open FROM intraday_bars WHERE symbol=? AND ts=?", (row.symbol, row.first)).fetchone()[
                    0
                ],
                connection.execute("SELECT close FROM intraday_bars WHERE symbol=? AND ts=?", (row.symbol, row.last)).fetchone()[
                    0
                ],
            )
            for row in complete.itertuples()
        ]
    complete["open"] = [quote[0] for quote in quotes]
    complete["close"] = [quote[1] for quote in quotes]
    complete["turnover"] = complete.close * complete.volume
    complete["day"] = pd.to_datetime(complete.day)
    panels = complete.set_index(["day", "symbol"])[["open", "close", "turnover"]].unstack().reindex(days)
    return tuple(panels[column] for column in ("open", "close", "turnover"))


def apply_session(session, account, state, day, open_prices, close_prices, candidates):
    """Save the session's opening fills, close mark and next-open signal together."""
    time = datetime.combine(day.date(), datetime.min.time(), tzinfo=IST) + timedelta(hours=9, minutes=15)
    positions = list(session.scalars(select(PaperPositionRecord)))
    if positions:
        state["held_sessions"] += 1
        remaining = []
        for pos in positions:
            price = open_prices.get(pos.symbol)
            if state["held_sessions"] < HOLD_SESSIONS or pd.isna(price) or not 0.5 < price / pos.avg_price < 1.8:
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
                    reason="TIME",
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
    account.last_mark = account.cash + sum(pos.qty * state["marks"][pos.symbol] for pos in positions)


def update(benchmark_close, open_prices, close, turnover, sectors, sessions):
    candidates = select_baskets(open_prices, close.assign(NIFTYBEES=benchmark_close), turnover, sectors, ACTIVATION)
    with sessions.begin() as session:
        session.execute(text("BEGIN IMMEDIATE"))
        account = session.get(PaperAccountRecord, 1)
        checkpoint = session.get(ControlFlag, STATE_KEY)
        if account is None:
            account = PaperAccountRecord(id=1, cash=CAPITAL, initial_cash=CAPITAL, last_mark=CAPITAL)
            checkpoint = ControlFlag(key=STATE_KEY, value=json.dumps({"pending": [], "held_sessions": 0}))
            session.add_all([account, checkpoint])
        state = json.loads(checkpoint.value)
        for i, day in enumerate(benchmark_close.index):
            label = day.date().isoformat()
            if label < ACTIVATION or (account.day and label <= account.day):
                continue
            if close.loc[day].notna().sum() == 0:
                break
            selected = [symbol for symbol, _ in candidates.get(i, [])]
            apply_session(session, account, state, day, open_prices.loc[day], close.loc[day], selected)
            session.flush()
        checkpoint.value = json.dumps(state)


def run(refresh=False):
    sessions = make_session_factory(f"sqlite:///{ROOT / 'rebound.db'}")
    series = benchmark(refresh)
    now = datetime.now(IST)
    cutoff = pd.Timestamp(now.date())
    series = series.loc[series.index < cutoff] if (now.hour, now.minute) < (15, 30) else series.loc[:cutoff]
    sectors = json.loads((ROOT / "research_cache/sectors.json").read_text())
    if series.empty or series.index[-1] < pd.Timestamp(ACTIVATION):
        with sessions.begin() as session:
            session.execute(text("BEGIN IMMEDIATE"))
            if session.get(PaperAccountRecord, 1) is None:
                session.add(PaperAccountRecord(id=1, cash=CAPITAL, initial_cash=CAPITAL, last_mark=CAPITAL))
                session.add(ControlFlag(key=STATE_KEY, value=json.dumps({"pending": [], "held_sessions": 0})))
    else:
        series = series.loc[(pd.Timestamp(ACTIVATION) - pd.Timedelta(days=45)) :]
        prices = archive(series.index, sectors)
        update(series, *prices, sectors, sessions)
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
    if state["pending"]:
        lines.append("Pending next open: " + ", ".join(state["pending"]))
    lines.extend(f"OPEN {symbol} × {qty} at ₹{price:,.2f}" for symbol, qty, price in positions)
    lines.extend(f"CLOSED {closed} {symbol} × {qty} · net ₹{pnl:,.2f}" for symbol, qty, closed, pnl in recent)
    return "\n".join(lines)


def report():
    print(status())
