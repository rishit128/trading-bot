"""Launcher for the intraday engines, each in its own paper account (dry run unless live), stepped together every five
minutes: the opening-range breakout, gap-only (the 2% gap bought at 09:30, no breakout), the news-catalyst engine
(exchange filings read by the AI, with its filing watcher in a background thread) and the broker-calls account."""

import dataclasses
import os
from datetime import datetime, timedelta, timezone
from functools import partial
from typing import Any, Callable, Dict, NamedTuple, Optional, Set

from sqlalchemy import select

from src.app.wiring import (
    calls_db_url,
    gaponly_db_url,
    intraday_db_url,
    load_settings_or_exit,
    make_paper_broker,
    news_db_url,
    open_house_calls,
)
from src.data.angel import CACHE_DIR, AngelStream, TradeToTrade, make_stream
from src.data.angel_bars import AngelBars
from src.data.angel_quotes import AngelQuotes, EntryContext, no_trade_to_trade
from src.data.in_play import InPlay
from src.data.india import IndiaClock
from src.data.intraday_bars import BarArchive, fetch_5m_bars, shared_download
from src.data.market_context import MarketContextProvider
from src.data.market_regime import RegimeProvider, with_regime
from src.data.sectors import load_sectors
from src.database import DecisionRecord, PaperPositionRecord, make_session_factory
from src.engine.costs import intraday_fees
from src.intraday.calls import CALLS_CASH, CallsEngine
from src.intraday.engine import IntradayEngine, run_together
from src.intraday.strategy import (
    GAP_ONLY_ENTRY_UNTIL,
    GAP_ONLY_LATEST_START,
    ORB_ENTRY_FROM,
    day_gains,
    find_gap_only_setup,
    find_orb_setup,
    gap_only_refusals,
    orb_leaders,
)
from src.intraday.universe import select_universe
from src.monitoring.heartbeat import Heartbeat
from src.monitoring.telegram import Notifier
from src.ops.shadow_watch import ShadowWatch
from src.versions import GAPONLY_VERSION

# The gap experiments, in the order they are stepped: (Telegram label, database, rule, last bar that may signal, version,
# latest start of the 09:30 step, refusals, whether one scan's setups share the free cash). Gap-only goes first because it
# trades on that one step and must not wait behind the others' work (the first engine also pays for the shared download); the
# breakout engine, which has all day, goes last. Same universe as the breakout engine; the 5-day download supplies the previous
# session's close.
GAP_EXPERIMENTS = (
    (
        "GAP-ONLY",
        gaponly_db_url,
        find_gap_only_setup,
        GAP_ONLY_ENTRY_UNTIL,
        GAPONLY_VERSION,
        GAP_ONLY_LATEST_START,
        gap_only_refusals,
        True,
    ),
)


def run_intraday(live: bool) -> None:
    """Run the three intraday paper strategies, each against its own account, until interrupted."""
    settings = load_settings_or_exit()
    token, chat_id = os.getenv("TELEGRAM_BOT_TOKEN"), os.getenv("TELEGRAM_CHAT_ID")
    notify = Notifier(token, chat_id).send if token and chat_id else None
    universe, label = select_universe(settings.intraday_universe)
    # Angel One streams the universe into angel_bars; its bars, prices and quote checks serve every account here (and the swing
    # bot's quote checks and prices), Yahoo being the automatic backup. See src.data.angel_bars.
    sessions = make_session_factory(intraday_db_url())
    angel = start_angel(settings, sessions, universe, notify)
    stream = angel.stream if angel else None
    in_play = angel.in_play if angel else None
    # symbol -> sector, the list first and then every NSE stock (the whole-market sector check); a stock not yet looked up
    # has no sector check
    sectors = load_sectors(CACHE_DIR, universe + sorted(set(angel.tokens) - set(universe)) if angel else universe)

    def orb_refusals(scan, day):
        """orb-v8: the market and the sectors from the whole-market scan; while it is stale, from the list's own bars (the
        stocks added from the scan are left out there, being chosen for rising)."""
        market = in_play.gains() if in_play else None
        if market is None:
            market = day_gains({s: f for s, f in scan.items() if s in base}, day)
        return orb_leaders(scan, day, sectors, market=market)

    base = set(universe)
    broker = make_paper_broker(settings, intraday_db_url(), fees=intraday_fees, stream=stream)

    def engine(account, **rule: Any) -> IntradayEngine:
        """One engine on its own paper account, with the shared universe and its own sizing (INTRADAY_* settings, not
        the swing account's: see Settings.intraday_risk_pct)."""
        return IntradayEngine(
            account,
            universe,
            account.clock,
            notify=notify,
            live=live,
            universe_source=label,
            max_positions=settings.intraday_max_positions,
            risk_pct=settings.intraday_risk_pct,
            max_position_pct=settings.intraday_max_position_pct,
            max_daily_loss_pct=settings.intraday_max_daily_loss_pct,
            context_fn=angel.context if angel else None,
            **rule,
        )

    # One download per cycle for all three engines (5 days: the gap rules need the previous close; the breakout rule uses
    # only today's rows). record_capped: a signal the 5-position limit left out is still recorded (as SKIPPED), so the
    # forward record covers every signal of the day, not only the first five.
    def yahoo_bars(symbols):
        return fetch_5m_bars(symbols, "5d")

    bars = shared_download(AngelBars(sessions, stream, yahoo_bars, settings.angel_bars) if stream else yahoo_bars)
    # The breakout engine also reads the broker's research calls and notes them on its signals; it trades on them (today's
    # Intraday buys join its scan, an open SELL call blocks a buy) only if INTRADAY_CALLS_ACT is on, so by default it stays
    # a clean control. The gap engines do not read them: they are a matched pair, and an input on one side would spoil the
    # comparison.
    house_calls = open_house_calls()
    engines = [
        engine(
            make_paper_broker(settings, db_url(), fees=intraday_fees, stream=stream),
            fetch_bars=bars,
            find_setup=rule,
            entry_until=until,
            label=name,
            version=version,
            step_deadline=deadline,
            refusals_fn=partial(refusals, sectors=sectors),
            record_capped=True,
            split_cash=split,
        )
        for name, db_url, rule, until, version, deadline, refusals, split in GAP_EXPERIMENTS
    ]
    engines.append(
        engine(
            broker,
            fetch_bars=bars,
            archive=BarArchive(broker.sessions) if settings.intraday_archive else None,
            find_setup=find_orb_setup,
            entry_from=ORB_ENTRY_FROM,
            refusals_fn=orb_refusals,
            priority_fn=day_gains,
            extra_fn=in_play.symbols if in_play else None,
            record_capped=True,
            house_calls_fn=house_calls.current,
            act_on_calls=settings.intraday_calls_act,
        )
    )
    news = build_news_engine(settings, universe, bars, notify, live, angel) if settings.news_engine else None
    if news is not None:
        engines.append(news)  # its AI work runs in the watcher's thread, and it must not delay the 09:30 gap step
    calls_account = make_paper_broker(
        dataclasses.replace(settings, paper_initial_cash=CALLS_CASH), calls_db_url(), fees=intraday_fees, stream=stream
    )
    engines.append(
        CallsEngine(
            calls_account,
            [],
            calls_account.clock,
            fetch_bars=bars,
            notify=notify,
            live=live,
            risk_pct=settings.intraday_risk_pct,
            max_daily_loss_pct=settings.intraday_max_daily_loss_pct,
            house_calls_fn=house_calls.current,
            breadth_fn=angel.breadth if angel else None,
            # the same Angel One entry checks as the other accounts: the market context is recorded with each signal (it
            # was missing here, so this account's trades could not be split by market) and a trade-to-trade stock is refused
            context_fn=angel.context if angel else None,
        )
    )
    mode = "PAPER ORDERS (separate intraday accounts)" if live else "DRY RUN (signals only)"
    print(f"intraday: opening-range breakout on {len(universe)} stocks [{label}], {mode}; square-off 15:15 IST")
    print(
        f"budget {settings.currency}{settings.paper_initial_cash:,.0f} per account, max {settings.intraday_max_positions} "
        f"positions, risk {settings.intraday_risk_pct:.2%} of equity per trade, "
        f"position cap {settings.intraday_max_position_pct:.0%} of equity"
    )
    print(
        "note: the backtest of this rule LOST money and an audit found no edge (see STRATEGY.md); "
        "this is paper trading to gather live evidence"
    )
    print(
        "breakout rule (orb-v9): only a stock up 2% on the day while 55% of all NSE stocks are up and its sector is not down, "
        "the strongest first; the list is joined during the day by the whole market's liquid movers (up 2%, Rs 5 crore "
        "traded); every other signal is recorded as skipped"
    )
    print(
        "gap-only (own account): the same gap, bought on the 09:30 close without a breakout, skipping crowded gap days "
        "stocks already up 3%, a weak market (under 40% of stocks up) and a falling sector; the stocks that qualify share "
        "the free cash (gaponly-v6)"
    )
    if news is not None:
        print(
            "news-catalyst (own account): exchange filings (BSE feed, NSE as backup) read by the AI; long only on material "
            "news by fixed rules (STRATEGY.md, News-Catalyst v1). Untested: paper only"
        )
    print(
        f"broker calls (own account, Rs {CALLS_CASH:,.0f}): follows the broker's Intraday BUY calls, "
        "except while under 40% of stocks are up (calls-v3); needs /research_start each day. "
        "Not proven: paper only"
    )
    if notify:
        for running in engines:
            notify(f"[{running.label}] started: {mode}")
        if live:
            clock = IndiaClock()
            ShadowWatch(lambda now: clock.is_open(now.replace(hour=12, minute=0, second=0)), notify).start()
    run_together(engines, heartbeat=Heartbeat.from_setting(settings.heartbeat_file))


class Angel(NamedTuple):
    stream: AngelStream
    context: Callable[[str, float], EntryContext]  # the quote checks and entry record, with the market regime added
    tokens: Dict[str, str]
    is_trade_to_trade: Callable[[str], bool]
    breadth: Callable[[], Optional[float]]  # the share of stocks up on the day right now; None when it cannot be measured
    in_play: InPlay  # the whole market's quotes: its movers join the breakout scan, its gains feed the market checks


def start_angel(settings, sessions, universe, notify) -> Optional[Angel]:
    """Start streaming Angel One's prices for the universe; None (with the reason printed) when it is off or cannot be used."""
    if not settings.angel_stream:
        return None
    made = make_stream(sessions, universe, CACHE_DIR, notify)
    if made is None:
        return None
    stream, tokens = made
    stream.start()
    quotes = AngelQuotes(lambda: stream.api, tokens, universe)
    is_trade_to_trade = TradeToTrade(CACHE_DIR)
    regime = RegimeProvider(MarketContextProvider(), sessions)
    context = with_regime(quotes.entry_context, regime)

    in_play = InPlay(lambda: stream.api, tokens, universe, stream.add)
    in_play.start()

    def breadth() -> Optional[float]:
        """The whole market's share of rising stocks (in-play scan); while that is stale, the list's (the regime's)."""
        whole = in_play.breadth()
        if whole is not None:
            return whole
        now = regime.current()
        share = now.facts.get("breadth") if now else None
        return float(share) if isinstance(share, (int, float)) else None

    return Angel(stream, no_trade_to_trade(context, is_trade_to_trade), tokens, is_trade_to_trade, breadth, in_play)


def swing_candidates(sessions, days: int = 10) -> Set[str]:
    """The stocks the swing bot analysed as possible buys in the last `days` days (its decisions), whose filings its AI reads."""
    since = datetime.now(timezone.utc) - timedelta(days=days)
    with sessions() as s:
        return set(
            s.scalars(
                select(DecisionRecord.symbol)
                .where(DecisionRecord.created_at >= since, DecisionRecord.candidate_source != "held")
                .distinct()
            )
        )


def swing_holdings(sessions) -> Set[str]:
    """The symbols the swing account holds now (its own database, read directly: no prices are needed)."""
    with sessions() as s:
        return set(s.scalars(select(PaperPositionRecord.symbol)))


def build_news_engine(settings, universe, bars, notify, live: bool, angel: Optional[Angel] = None) -> Optional[Any]:
    """The news-catalyst engine on its own paper account, with its filing watcher started; None (and a printed reason) when it
    cannot run: it needs an AI model and the BSE -> NSE symbol map. `angel` is set when Angel One is in use: it
    drops stocks Angel One lists only as BE (trade-to-trade) when it starts (the entry check covers a stock that moves later), gives the live price when a filing is seen and the circuit,
    spread and F&O checks at each entry."""
    from src.data.filings import FeedReader, load_bse_nse_map
    from src.data.india import IndiaClock
    from src.llm import LLMClient
    from src.news.engine import NewsEngine
    from src.news.universe import NewsUniverse
    from src.news.watcher import FilingWatcher

    if not settings.news_models or not os.getenv("OPENROUTER_API_KEY"):
        print("news-catalyst engine NOT started: it needs OPENROUTER_API_KEY and a model to read the filings")
        return None
    try:
        mapping = load_bse_nse_map(CACHE_DIR)
    except Exception as e:
        print(f"news-catalyst engine NOT started: no BSE -> NSE symbol map ({type(e).__name__}: {e})")
        return None
    swing_sessions = make_session_factory(settings.database_url)
    broker = make_paper_broker(settings, news_db_url(), fees=intraday_fees, stream=angel.stream if angel else None)
    news_universe = NewsUniverse([s for s in universe if angel is None or (s in angel.tokens and not angel.is_trade_to_trade(s))])
    calendar = IndiaClock()
    FilingWatcher(
        broker.sessions,
        FeedReader(mapping),
        LLMClient.from_settings(dataclasses.replace(settings, models=settings.news_models)),
        lambda: set(news_universe.symbols()),
        is_session_day=calendar.is_open,
        notify=notify,
        price_fn=angel.stream.last_price if angel else lambda symbol: None,
        held_fn=lambda: swing_holdings(swing_sessions),
        candidates_fn=lambda: swing_candidates(swing_sessions),
    ).start()
    symbols = news_universe.symbols()
    return NewsEngine(
        broker,
        symbols,
        broker.clock,
        fetch_bars=bars,
        notify=notify,
        live=live,
        universe_source=f"news universe: top {len(symbols)} by traded value, price >= Rs 100, >= Rs 50 cr a day",
        risk_pct=settings.intraday_risk_pct,
        max_position_pct=settings.intraday_max_position_pct,
        max_daily_loss_pct=min(NewsEngine.max_daily_loss_pct, settings.intraday_max_daily_loss_pct),
        universe_fn=news_universe.symbols,
        context_fn=angel.context if angel else None,
    )
