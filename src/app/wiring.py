"""Wiring shared by the command-line entry point and the reports: the market wiring and the paper-broker factory."""

import logging
import os
import sys
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Callable, Optional

from src.config import Settings, load_settings
from src.data.intraday_bars import BarArchive
from src.data.market_data import cached_per_session, fetch_snapshot
from src.data.universe import ScreenConfig, UniverseScreener
from src.engine.ports import Broker

log = logging.getLogger(__name__)


@dataclass
class MarketWiring:
    """Everything that differs per market: broker, data functions and universe scanner."""

    broker: Broker
    snapshot_fn: Callable
    screener: Optional[UniverseScreener]
    broker_label: str
    quote_fn: Optional[Callable[[str], float]] = None  # live price at execution time


def screen_config(settings: Settings) -> ScreenConfig:
    """Scanner thresholds taken from settings."""
    return ScreenConfig(
        settings.max_candidates,
        settings.min_price,
        settings.min_traded_value,
        settings.max_daily_volatility,
        affordable_pct=settings.risk.min_position_pct,
    )


def build_india_screener(settings: Settings) -> UniverseScreener:
    """Whole-NSE scanner: the stock list from Yahoo (or a hand-saved NSE list), bars from Yahoo. The list is pre-cut to
    stocks Yahoo shows trading at least half the liquidity floor, so the daily bar download stays small."""
    from src.data.india import load_nse_symbols, yf_bar_fetcher

    return UniverseScreener(
        lambda: load_nse_symbols(min_traded_value=settings.min_traded_value),
        yf_bar_fetcher(),
        screen_config(settings),
        chunk=200,
        use_delivery_filter=settings.delivery_filter,
    )


def intraday_db_url() -> str:
    """The intraday paper account lives in its own database so swing and intraday results never mix."""
    return os.getenv("INTRADAY_DATABASE_URL", "sqlite:///intraday.db")


def real_db_url() -> str:
    """REAL orders sent to Angel One (src.real), kept apart from every paper account."""
    return os.getenv("REAL_DATABASE_URL", "sqlite:///real.db")


def build_real_mirror(settings: Settings, control, paper, notify):
    """REAL money for the SWING account only (src.real.mirror): None unless REAL_TRADING or REAL_TEST is on and the swing
    bot places paper orders. Angel One is logged in to only when a real order or /real_status first needs it."""
    if not (settings.real_trading or settings.real_test) or settings.dry_run:
        return None
    from src.data.angel import CACHE_DIR, AngelSession, load_instruments
    from src.data.india import IndiaClock
    from src.database import make_session_factory
    from src.engine import core_sleeve
    from src.real.mirror import RealMirror
    from src.real.orders import AngelOrders

    session, clock = AngelSession(), IndiaClock()

    def tokens():
        listed = load_instruments(CACHE_DIR)
        return {s: t for s, t in listed.tokens.items() if s not in listed.trade_to_trade}  # -EQ lines only

    def paper_capital() -> float:
        """The swing paper account's capital (initial cash, raised with every top-up): the base of the real ratio."""
        from src.database.models import PaperAccountRecord

        with paper.sessions() as s:
            acct = s.get(PaperAccountRecord, 1)
            return float(acct.initial_cash) if acct else 0.0

    return RealMirror(
        AngelOrders(session.api, tokens),
        make_session_factory(real_db_url()),
        control,
        paper.holdings,
        clock.is_open,
        clock.today_ist,
        active=settings.real_trading,
        test_enabled=settings.real_test,
        test_max=settings.real_test_max,
        budget=settings.real_budget,
        paper_capital=paper_capital,
        core=core_sleeve.parse(settings.core_sleeve),
        notify=notify,
    )


def news_db_url() -> str:
    """The news-catalyst paper strategy's own account and its filing log (src.news)."""
    return os.getenv("NEWS_DATABASE_URL", "sqlite:///news.db")


def gaponly_db_url() -> str:
    """The gap-only paper account (a 2% gap bought on the 09:30 close, no breakout)."""
    return os.getenv("GAPONLY_DATABASE_URL", "sqlite:///gaponly.db")


def calls_db_url() -> str:
    """The broker-calls paper account (src.intraday.calls), separate from every other account."""
    return os.getenv("CALLS_DATABASE_URL", "sqlite:///broker_calls.db")


def house_calls_db_url() -> str:
    """The latest snapshot of the broker's research calls: written by the research watch (swing container), read by the
    swing pipeline and the breakout engine (intraday container), so it lives in the volume both share."""
    return os.getenv("HOUSE_CALLS_DATABASE_URL", "sqlite:///house_calls.db")


def open_house_calls():
    """The house-call snapshot store (src.data.house_calls)."""
    from src.data.house_calls import HouseCallStore
    from src.database import make_session_factory

    return HouseCallStore(make_session_factory(house_calls_db_url()))


def open_bar_archive() -> BarArchive:
    """The archive of 5-minute bars kept in the intraday database (see src.data.intraday_bars)."""
    from src.database import make_session_factory

    return BarArchive(make_session_factory(intraday_db_url()))


def price_feed(settings: Settings, stream=None):
    """Yahoo's 5-minute feed, or Angel One's bars (read from the intraday database, where the intraday process saves them) with
    Yahoo as the backup, unless ANGEL_BARS is off or there are no Angel One keys."""
    from src.data.angel import credentials_set
    from src.data.angel_bars import AngelPriceFeed, AngelTrust
    from src.data.india import IntradayFeed
    from src.database import make_session_factory

    yahoo = IntradayFeed()
    if settings.angel_bars == "off" or not credentials_set():
        return yahoo
    sessions = make_session_factory(intraday_db_url())
    return AngelPriceFeed(sessions, yahoo, AngelTrust(sessions, settings.angel_bars), stream)


def swing_entry_context(settings: Settings):
    """Angel One's circuit and spread checks for the swing bot's BUYs (it has no stream; it logs in on first use), or None when
    Angel One is off, has no keys or has no instrument list."""
    from src.data.angel import CACHE_DIR, AngelSession, credentials_set, load_tokens
    from src.data.angel_quotes import AngelQuotes

    if not settings.angel_stream or not credentials_set():
        return None
    from src.data.india import IST
    from src.data.market_context import MarketContextProvider
    from src.data.market_regime import RegimeProvider, with_regime
    from src.database import make_session_factory
    from src.news.results_calendar import with_results

    try:
        quotes = AngelQuotes(AngelSession().api, load_tokens(CACHE_DIR))
        with_market = with_regime(
            quotes.entry_context, RegimeProvider(MarketContextProvider(), make_session_factory(intraday_db_url()))
        )
        return with_results(with_market, make_session_factory(news_db_url()), lambda: datetime.now(IST).date())
    except Exception:
        log.exception("no Angel One instrument list: the swing bot's buys go without the circuit check")
        return None


def make_paper_broker(settings: Settings, database_url: Optional[str] = None, fees: Optional[Callable] = None, stream=None):
    """A PaperBroker on the given database (default: the swing account) with live NSE prices and the IST market clock.

    Only the swing account sweeps idle cash (CASH_YIELD_PCT): the intraday account is flat every night, so a liquid-fund
    sweep does not describe it. The report commands build the swing broker through here too, so they credit interest
    the same way the running bot does. Prices come from Angel One's bars (see `price_feed`), Yahoo being the backup;
    `stream` is the running Angel One stream when the caller has one."""
    from src.data.india import IndiaClock, yahoo_corporate_actions
    from src.database import make_session_factory
    from src.engine.costs import india_delivery_fees
    from src.engine.paper_broker import PaperBroker

    url = database_url or settings.database_url
    swing = url == settings.database_url  # the intraday account is flat every night: no sweep, no ex-dates to cross
    return PaperBroker(
        make_session_factory(url),
        price_feed(settings, stream),
        IndiaClock(),
        initial_cash=settings.paper_initial_cash,
        fees=fees or india_delivery_fees,
        cash_yield=settings.cash_yield_pct if swing else 0.0,
        corporate_actions=yahoo_corporate_actions if swing else None,
    )


def build_market_wiring(settings: Settings, sessions) -> MarketWiring:
    """Assemble the broker and data functions for the configured market."""
    from src.data.india import SUFFIX, IndiaClock, yahoo_corporate_actions
    from src.engine.paper_broker import PaperBroker

    clock, feed = IndiaClock(), price_feed(settings)
    broker = PaperBroker(
        sessions,
        feed,
        clock,
        initial_cash=settings.paper_initial_cash,
        cash_yield=settings.cash_yield_pct,
        corporate_actions=yahoo_corporate_actions,
    )
    screener = build_india_screener(settings) if settings.universe == "market" else None

    # Analyse the last COMPLETED session only (stable prompts all day -> cacheable, and matches the backtest), then
    # size/bracket the order off the live price. A session Yahoo has not posted a daily bar for yet is completed from
    # the same feed's 5-minute bars.
    def recent_5m(symbol: str):
        return feed.bars_since(symbol, datetime.now(timezone.utc) - timedelta(days=7))

    return MarketWiring(
        broker,
        cached_per_session(
            lambda s: fetch_snapshot(s, suffix=SUFFIX, as_of=clock.last_completed_session, intraday=recent_5m),
            clock.last_completed_session,
        ),
        screener,
        "built-in paper simulator",
        quote_fn=feed.last_price,
    )


def load_settings_or_exit() -> Settings:
    """The validated settings, or a clear message and exit code 1 (what every command-line entry point wants)."""
    try:
        return load_settings()
    except ValueError as e:
        sys.exit(f"Invalid configuration: {e}")
