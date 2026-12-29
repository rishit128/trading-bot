"""Angel One's live market data (the broker's own feed; Yahoo stays the backup): log in, stream the intraday stocks' ticks,
build 5-minute bars and save them in `angel_bars`. src.data.angel_bars serves them to the engines, src.data.angel_quotes gives
the circuit limits, spread and F&O context. Only data calls are made, never orders. Credentials come from ANGEL_* in .env and
are never logged."""

import json
import logging
import os
import threading
import time
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from datetime import time as dtime
from pathlib import Path
from typing import Any, Callable, Dict, FrozenSet, List, Optional, Tuple

import pandas as pd

from src.data.india import IST

log = logging.getLogger(__name__)

BAR = timedelta(minutes=5)
CACHE_DIR = Path("research_cache")  # the BSE -> NSE symbol map and the Angel One token list (git-ignored)
INSTRUMENT_FILE = "angel_instruments.json"  # refreshed on the first read of each day: the exchange moves stocks between series
SWEEP = 2.0  # seconds between checks for bars whose five minutes have passed
STALE_AFTER = 90.0  # seconds without a tick before the stream counts as down
SILENT_AFTER = 120.0  # seconds without a tick, in the session, before the stream is closed and opened again
STEADY = 600.0  # a stream that lasted this long is reconnected at once; one that keeps dropping waits longer each time
SESSION_START, SESSION_END = dtime(9, 15), dtime(15, 30)
LOGIN_FROM, LOGIN_UNTIL = (8, 45), (15, 40)  # IST: log in before the open, drop the stream after the close
QUOTE_MODE = 2  # last price and the day's cumulative volume
CANDLE_PACE = 1.1  # seconds between historical-candle requests (the broker refuses faster ones: 'exceeding access rate')
CANDLE_TRIES = 3
HISTORY_DAYS = 10  # calendar days of earlier sessions fetched for a stock with none saved (about 7 sessions)
REQUIRED_KEYS = ("ANGEL_API_KEY", "ANGEL_CLIENT_CODE", "ANGEL_PIN", "ANGEL_TOTP_SECRET")


def credentials_set() -> bool:
    return all(os.getenv(k) for k in REQUIRED_KEYS)


@dataclass(frozen=True)
class Instruments:
    tokens: Dict[str, str]  # symbol -> Angel One token, for every stock with bars: -EQ, and -BE for a stock with no -EQ line
    trade_to_trade: FrozenSet[str]  # the stocks listed only as -BE: every trade is delivery, so no same-day square-off


def instruments(master: List[dict]) -> Instruments:
    """The NSE cash stocks of the scrip master. The other series (bonds, ETFs on SME platforms and so on) are left out."""
    equity, be = {}, {}
    for r in master:
        if r.get("exch_seg") == "NSE":
            series = str(r.get("symbol", "")).rsplit("-", 1)[-1]
            if series == "EQ":
                equity[r["name"]] = str(r["token"])
            elif series == "BE":
                be[r["name"]] = str(r["token"])
    return Instruments({**be, **equity}, frozenset(be.keys() - equity.keys()))


def load_instruments(cache_dir: Path) -> Instruments:
    """Today's instrument list, from a cache refreshed once a day; a failed refresh keeps the old copy, and with none at all it
    raises."""
    from src.data.filings import scrip_master

    path = cache_dir / INSTRUMENT_FILE
    if path.exists() and date.fromtimestamp(path.stat().st_mtime) == date.today():
        return _read_instruments(path)
    try:
        found = instruments(scrip_master())
    except Exception:
        if path.exists():
            log.exception("could not refresh the Angel One instrument list; using the old copy")
            return _read_instruments(path)
        raise
    cache_dir.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"tokens": found.tokens, "trade_to_trade": sorted(found.trade_to_trade)}), encoding="utf-8")
    return found


def _read_instruments(path: Path) -> Instruments:
    body = json.loads(path.read_text(encoding="utf-8"))
    return Instruments(body["tokens"], frozenset(body["trade_to_trade"]))


def load_tokens(cache_dir: Path) -> Dict[str, str]:
    return load_instruments(cache_dir).tokens


class TradeToTrade:
    """Whether a stock is trade-to-trade today, for the intraday accounts' entry check. The list is read once a day; if it
    cannot be read the last one stands."""

    def __init__(self, cache_dir: Path, today: Callable[[], date] = date.today):
        self.cache_dir, self.today = cache_dir, today
        self.day: Optional[date] = None
        self.symbols: FrozenSet[str] = frozenset()

    def __call__(self, symbol: str) -> bool:
        if self.day != self.today():
            try:
                self.symbols = load_instruments(self.cache_dir).trade_to_trade
                self.day = self.today()
            except Exception:
                log.exception("could not read the trade-to-trade list; using the last one")
        return symbol in self.symbols


def _silence_sdk_log() -> None:
    """The SDK logs every failed request with its headers, which carry the login token and key, to the console and to
    logs/<date>/app.log; our own code logs the failures without them."""
    import logzero

    logzero.logger.setLevel(logging.CRITICAL)
    for handler in list(logzero.logger.handlers):
        logzero.logger.removeHandler(handler)


def login():
    """A logged-in SmartConnect session (raises when the broker refuses)."""
    import pyotp
    from SmartApi import SmartConnect

    api = SmartConnect(api_key=os.environ["ANGEL_API_KEY"])
    _silence_sdk_log()
    totp = pyotp.TOTP(os.environ["ANGEL_TOTP_SECRET"]).now()
    reply = api.generateSession(os.environ["ANGEL_CLIENT_CODE"], os.environ["ANGEL_PIN"], totp)
    if not reply.get("status"):
        raise RuntimeError(f"Angel One login refused: {reply.get('message')}")
    return api, reply["data"]["jwtToken"], reply["data"]["feedToken"]


class AngelSession:
    """A logged-in session for quote calls from a process that does not stream (the swing bot): it logs in at first use and
    again on each new day, as the broker's tokens last one day."""

    def __init__(self):
        self._api: Any = None
        self._day = ""
        self._lock = threading.Lock()

    def api(self) -> Any:
        today = datetime.now(IST).date().isoformat()
        with self._lock:
            if self._api is None or self._day != today:
                self._api, _, _ = login()
                self._day = today
            return self._api


def bar_start(when: datetime) -> datetime:
    """The UTC start of the 5-minute bar containing `when`."""
    local = when.astimezone(IST)
    return local.replace(minute=local.minute - local.minute % 5, second=0, microsecond=0).astimezone(timezone.utc)


class BarBuilder:
    """Turns ticks into 5-minute bars. A bar is complete once its five minutes have passed; its volume is the day's cumulative
    volume at its last tick less that at the previous bar's last tick. Ticks outside 09:15-15:30 (pre-open, closing session)
    are not part of any bar.

    A tick is a snapshot of the last price, not every trade, so ticks alone miss a bar's extremes (on 2026-11-17..12-01 the
    live 09:15 bar of AFCONS, IGIL, HEGAM and DABUR had a high 0.1-0.3% under the broker's candle, and the breakout fired
    against a range that was too low). The quote also carries the day's open, high and low: when the day's high (low) moves
    while a bar is forming, that new extreme happened in this bar, so the bar's high (low) takes it; the 09:15 bar takes the
    day's open and the extremes seen at its first tick."""

    def __init__(self):
        self.building: Dict[str, dict] = {}  # symbol -> the bar being built
        self.previous_volume: Dict[str, float] = {}  # symbol -> cumulative volume at the end of its last finished bar
        self.finished: List[dict] = []
        self.day_range: Dict[str, tuple] = {}  # symbol -> the day's (high, low) at its previous tick

    def tick(
        self,
        symbol: str,
        when: datetime,
        price: float,
        cumulative_volume: float,
        day_open: Optional[float] = None,
        day_high: Optional[float] = None,
        day_low: Optional[float] = None,
    ) -> None:
        if not SESSION_START <= when.astimezone(IST).time() < SESSION_END:
            return
        start = bar_start(when)
        bar = self.building.get(symbol)
        if bar is not None and start < bar["ts"]:
            return  # a late tick for a bar already passed
        if bar is not None and start > bar["ts"]:
            self._finish(symbol)
            bar = None
        if bar is None:
            opening = start.astimezone(IST).time() == SESSION_START and symbol not in self.day_range
            first = day_open if opening and day_open and day_open > 0 else price
            bar = self.building[symbol] = {"symbol": symbol, "ts": start, "open": first, "high": first, "low": first}
        bar["high"], bar["low"], bar["close"], bar["cum"] = (
            max(bar["high"], price),
            min(bar["low"], price),
            price,
            cumulative_volume,
        )
        if day_high and day_low and day_high > 0 and day_low > 0:
            seen = self.day_range.get(symbol)
            opening = start.astimezone(IST).time() == SESSION_START
            if (seen is None and opening) or (seen is not None and day_high > seen[0]):
                bar["high"] = max(bar["high"], day_high)
            if (seen is None and opening) or (seen is not None and day_low < seen[1]):
                bar["low"] = min(bar["low"], day_low)
            self.day_range[symbol] = (day_high, day_low)

    def _finish(self, symbol: str) -> None:
        bar = self.building.pop(symbol)
        before = self.previous_volume.get(symbol)
        self.previous_volume[symbol] = bar["cum"]
        if before is None and bar["ts"].astimezone(IST).time() != SESSION_START:
            return  # the stream joined mid-session: this bar's start and its volume are unknown (the backfill supplies it)
        bar["volume"] = bar["cum"] - (before or 0.0)
        self.finished.append(bar)

    def take(self, now: datetime) -> List[dict]:
        """The finished bars, including those whose five minutes have ended by `now` with no later tick (a quiet stock)."""
        for symbol in [s for s, b in self.building.items() if b["ts"] + BAR <= now]:
            self._finish(symbol)
        out, self.finished = self.finished, []
        return out


def bar_row(symbol: str, ts: datetime, o: float, h: float, low: float, c: float, volume: float, seen_at: datetime) -> dict:
    return {
        "symbol": symbol,
        "ts": ts,
        "day": ts.astimezone(IST).date().isoformat(),
        "open": o,
        "high": h,
        "low": low,
        "close": c,
        "volume": volume,
        "seen_at": seen_at,
    }


class AngelStream:
    """Streams the given stocks and saves each finished 5-minute bar. `run` keeps the stream up through the session, logging in
    afresh each day; a failed login or dropped stream is retried, and the first failure of a day is sent to `notify`. After a
    (re)connect (also after SILENT_AFTER seconds without a tick) the bars the stream has not seen are fetched from Angel One's candles; until then `ready()` is False
    and the engines read Yahoo."""

    def __init__(
        self,
        sessions,
        symbols: List[str],
        tokens: Dict[str, str],
        notify: Optional[Callable[[str], object]] = None,
        refresh: Optional[Callable[[], Dict[str, str]]] = None,
    ):
        self.sessions, self.notify = sessions, notify
        self.symbols, self.refresh, self.all_tokens = symbols, refresh, tokens
        self.base = list(symbols)
        self._use_tokens(tokens)
        self.builder = BarBuilder()
        self.lock = threading.Lock()
        self.api: Any = None  # the logged-in session, shared with src.data.angel_quotes
        self.prices: Dict[str, float] = {}
        self.last_tick = 0.0
        self.live_on = ""  # the last day a price of that day arrived: on a holiday the silence is normal
        self.connection = 0  # counts the connections, so a dropped one's backfill stops
        self.backfilled = False
        self.alerted_on = ""
        self.logged_in_on = ""
        self.symbols_day = ""  # the day `symbols` were last reset to the fixed list
        self.ws: Any = None  # the open websocket, so stocks added mid-session can be subscribed (`add`)

    def _use_tokens(self, tokens: Dict[str, str]) -> None:
        self.tokens = {s: tokens[s] for s in self.symbols if s in tokens}
        self.symbol_of = {token: s for s, token in self.tokens.items()}

    def refresh_tokens(self) -> None:
        """Today's tokens before a login: a stock that changed series has a new one, and the bots run for days. The shared map
        is updated in place, as the quotes use it too."""
        if self.refresh is None:
            return
        try:
            fresh = self.refresh()
        except Exception:
            log.exception("could not refresh the Angel One tokens; keeping the old ones")
            return
        self.all_tokens.clear()
        self.all_tokens.update(fresh)
        self._use_tokens(self.all_tokens)

    def add(self, symbols: List[str]) -> None:
        """Stream more stocks from now on (src.data.in_play): subscribe them on the open websocket and fetch their earlier bars
        in the background. A stock without a token is ignored. The list returns to the fixed one at the next login."""
        new = [s for s in symbols if s not in self.tokens and s in self.all_tokens]
        if not new:
            return
        self.symbols = list(self.symbols) + new
        self._use_tokens(self.all_tokens)
        tokens = {s: self.tokens[s] for s in new}
        if self.ws is not None:
            try:
                self.ws.subscribe("inplay", QUOTE_MODE, [{"exchangeType": 1, "tokens": list(tokens.values())}])
            except Exception as e:
                log.warning("could not subscribe %d added stocks (%s: %s)", len(new), type(e).__name__, e)
        threading.Thread(target=self.backfill, kwargs={"only": tokens}, daemon=True, name="angel-backfill-added").start()

    def ready(self) -> bool:
        """True while ticks are arriving and the day's earlier bars are in."""
        return self.backfilled and time.monotonic() - self.last_tick < STALE_AFTER

    def last_price(self, symbol: str) -> Optional[float]:
        return self.prices.get(symbol)

    def forming(self, symbol: str) -> Optional[dict]:
        """The bar being built for `symbol` (its highs and lows so far are real prints), or None."""
        with self.lock:
            bar = self.builder.building.get(symbol)
            return dict(bar) if bar else None

    def on_tick(self, _ws, message) -> None:
        if not isinstance(message, dict):
            return
        symbol, stamp = self.symbol_of.get(str(message.get("token", "")).strip('"')), message.get("exchange_timestamp")
        if symbol is None or not stamp:
            return
        price = message["last_traded_price"] / 100
        with self.lock:
            self.last_tick, self.prices[symbol] = time.monotonic(), price
            self.live_on = max(self.live_on, datetime.fromtimestamp(stamp / 1000, IST).date().isoformat())
            self.builder.tick(
                symbol,
                datetime.fromtimestamp(stamp / 1000, timezone.utc),
                price,
                float(message.get("volume_trade_for_the_day", 0)),
                (message.get("open_price_of_the_day") or 0) / 100,
                (message.get("high_price_of_the_day") or 0) / 100,
                (message.get("low_price_of_the_day") or 0) / 100,
            )

    def save(self, now: Optional[datetime] = None) -> int:
        now = now or datetime.now(timezone.utc)
        with self.lock:
            bars = self.builder.take(now)
        return self._insert(
            [bar_row(b["symbol"], b["ts"], b["open"], b["high"], b["low"], b["close"], b["volume"], now) for b in bars]
        )

    def _insert(self, rows: List[dict]) -> int:
        from sqlalchemy.dialects.sqlite import insert

        from src.database import AngelBarRecord

        if rows:
            with self.sessions() as s:
                s.execute(insert(AngelBarRecord).prefix_with("OR IGNORE"), rows)
                s.commit()
        return len(rows)

    def has_history(self) -> set:
        """The symbols with bars on an earlier session already saved."""
        from sqlalchemy import select

        from src.database import AngelBarRecord

        today = datetime.now(IST).date().isoformat()
        with self.sessions() as s:
            return set(s.scalars(select(AngelBarRecord.symbol).where(AngelBarRecord.day < today).distinct()))

    def backfill(self, now: Optional[datetime] = None, only: Optional[Dict[str, str]] = None) -> None:
        """The bars the stream has not seen, from the broker's candles: today's earlier bars, and for a stock with no earlier
        session saved the previous HISTORY_DAYS calendar days too (one request each), so the engines have the previous close
        and time-of-day volumes from the first day. Mid-session it starts at the next bar boundary, so that the bar the stream
        joined in the middle of is complete. Before the open nothing has traded today, so a stock with history needs no
        request: asking for a range that has not begun fails, and the retries kept the feed on Yahoo until about 10:05.
        `only`: just these stocks (symbol -> token), added mid-session; the stream's readiness is left as it is."""
        connection = self.connection
        now = now or datetime.now(timezone.utc)
        local = now.astimezone(IST)
        if local.time() >= dtime(9, 20):
            time.sleep(max(0.0, (bar_start(now) + BAR - now).total_seconds() + 3))
        before_open = local.time() < SESSION_START
        today, known, failed = local.date(), self.has_history(), 0
        for symbol, token in (only if only is not None else self.tokens).items():
            if only is None and self.connection != connection:
                return  # the stream has reconnected since: its own backfill does this
            if before_open and symbol in known:
                continue
            start = today if symbol in known else today - timedelta(days=HISTORY_DAYS)
            candles: list = []
            last_error = ""
            for attempt in range(CANDLE_TRIES):
                end = datetime.now(IST)
                try:
                    reply = self.api.getCandleData(
                        {
                            "exchange": "NSE",
                            "symboltoken": token,
                            "interval": "FIVE_MINUTE",
                            "fromdate": f"{start} 09:15",
                            "todate": f"{end:%Y-%m-%d %H:%M}",
                        }
                    )
                    candles = reply.get("data") or []
                    break
                except Exception as e:
                    last_error = f"{type(e).__name__}: {str(e)[:120]}"
                    log.debug("candles for %s failed (try %d of %d): %s", symbol, attempt + 1, CANDLE_TRIES, last_error)
                    time.sleep(CANDLE_PACE * 3 * (attempt + 1))
            else:
                log.warning("candles for %s: gave up after %d tries (%s)", symbol, CANDLE_TRIES, last_error)
                failed += 1
            seen = datetime.now(timezone.utc)
            rows = []
            for stamp, o, h, low, c, v in candles:
                ts = pd.Timestamp(stamp).tz_convert("UTC").to_pydatetime()
                if ts + BAR <= seen:  # a bar still in progress would be saved incomplete and win over the stream's
                    rows.append(bar_row(symbol, ts, o, h, low, c, float(v), seen))
            self._insert(rows)
            time.sleep(CANDLE_PACE)
        log.info("Angel One backfill done for %d stocks (%d requests failed)", len(only or self.tokens), failed)
        if only is None and self.connection == connection:
            self.backfilled = True

    def _alert_once(self, text: str) -> None:
        today = datetime.now(IST).date().isoformat()
        if self.notify and self.alerted_on != today:
            self.alerted_on = today
            self.notify(f"[ANGEL] ⚠️ {text}; Yahoo is used instead")

    def _tell_login(self) -> None:
        """Telegram: the day's first successful login (a dropped stream that reconnects is not announced again)."""
        today = datetime.now(IST).date().isoformat()
        if self.notify and self.logged_in_on != today:
            self.logged_in_on = today
            self.notify(f"[ANGEL] ✅ logged in at {datetime.now(IST):%H:%M}; streaming {len(self.symbol_of)} stocks")

    def _stream(self) -> None:
        from SmartApi.smartWebSocketV2 import SmartWebSocketV2

        today = datetime.now(IST).date().isoformat()
        if self.symbols_day != today:
            self.symbols, self.symbols_day = list(self.base), today  # yesterday's added stocks go; a reconnect keeps today's
        self.refresh_tokens()
        self._use_tokens(self.all_tokens)
        self.api, jwt, feed = login()
        self._tell_login()
        ws = SmartWebSocketV2(jwt, os.environ["ANGEL_API_KEY"], os.environ["ANGEL_CLIENT_CODE"], feed, max_retry_attempt=0)
        ws.on_open = lambda _w: ws.subscribe("bars", QUOTE_MODE, [{"exchangeType": 1, "tokens": list(self.symbol_of)}])
        ws.on_data = self.on_tick
        ws.on_error = lambda _w, *e: log.warning("Angel One stream error: %s", e)
        stopped = threading.Event()
        # SmartApi's own close handler takes too few arguments for the installed websocket-client, so it raises and on_close is
        # never called: a dropped stream looked open for the rest of the day (7 of 10 sessions to 2026-12-28).
        ws._on_close = lambda *_: stopped.set()

        def connect() -> None:
            try:
                ws.connect()  # returns, or raises, when the connection ends
            finally:
                stopped.set()

        self.ws = ws
        self.connection += 1
        self.builder, self.backfilled, self.last_tick = BarBuilder(), False, time.monotonic()
        threading.Thread(target=connect, daemon=True, name="angel-ws").start()
        threading.Thread(target=self.backfill, daemon=True, name="angel-backfill").start()
        while not stopped.is_set() and not self._silent() and self._in_hours():
            time.sleep(SWEEP)
            self.save()
        self.ws, self.backfilled = None, False
        ws.close_connection()
        if not self._in_hours():
            self.save(datetime.now(timezone.utc) + BAR)  # the last bar of the session (a dropped stream's is incomplete)

    def _silent(self, now: Optional[datetime] = None) -> bool:
        """No price for SILENT_AFTER seconds inside a session that has had prices today."""
        local = (now or datetime.now(timezone.utc)).astimezone(IST)
        if self.live_on != local.date().isoformat() or not SESSION_START <= local.time() < SESSION_END:
            return False
        return time.monotonic() - self.last_tick > SILENT_AFTER

    @staticmethod
    def _in_hours() -> bool:
        local = datetime.now(IST)
        return local.weekday() < 5 and LOGIN_FROM <= (local.hour, local.minute) < LOGIN_UNTIL

    def run(self) -> None:
        wait = 30.0
        while True:
            if not self._in_hours():
                time.sleep(60)
                continue
            started = time.monotonic()
            try:
                self._stream()
                if not self._in_hours():
                    wait = 30.0
                    continue
                steady = time.monotonic() - started >= STEADY
                wait = 30.0 if steady else min(wait * 2, 600)
                log.warning("Angel One stream dropped; reconnecting in %.0fs", 5 if steady else wait)
                if not steady:
                    self._alert_once("Angel One's price stream keeps dropping")
                time.sleep(5 if steady else wait)  # reconnected, not hammered
            except Exception as e:
                log.warning("Angel One stream failed (%s: %s); retrying in %.0fs", type(e).__name__, str(e)[:200], wait)
                self._alert_once(f"Angel One stream or login failed ({type(e).__name__})")
                time.sleep(wait)
                wait = min(wait * 2, 600)

    def start(self) -> None:
        threading.Thread(target=self.run, name="angel-stream", daemon=True).start()


def make_stream(sessions, universe: List[str], cache_dir: Path, notify) -> Optional[Tuple[AngelStream, Dict[str, str]]]:
    """The stream and the full token map, or None (with the reason logged) when Angel One cannot be used."""
    if not credentials_set():
        log.warning("angel: ANGEL_* credentials missing, Yahoo only")
        return None
    try:
        tokens = load_tokens(cache_dir)
    except Exception as e:
        log.warning("angel: no instrument list (%s: %s), Yahoo only", type(e).__name__, e)
        return None
    return AngelStream(sessions, universe, tokens, notify, refresh=lambda: load_tokens(cache_dir)), tokens
