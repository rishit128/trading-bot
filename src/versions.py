"""Version stamps recorded with every decision so behaviour changes can be attributed without guessing.

Bump FEATURE_VERSION when the indicator inputs to the prompt change, PROMPT_VERSION when the technical prompt text
changes, SCHEMA_VERSION when the model's output schema changes, and STRATEGY_VERSION when the decision or execution
rules change. The decisions table stores these per-decision (columns added by the automatic migration), so a report
can answer "why did behaviour change on that date" by comparing stamps instead of guessing."""

FEATURE_VERSION = "indicators-v4"  # v3 + 12-1 month momentum (the scanner's ranking signal) in the snapshot
# filings-v1 (swing-v8): the AI no longer analyses the chart; it reads the stock's last 30 days of filings and the broker call
# and may answer BLOCK with a cited reason (src.agents.filings.prompts). Up to technical-v13 the analyst's prompt (removed
# 2026-12-08; in git history).
PROMPT_VERSION = "filings-v1"
SCHEMA_VERSION = "signal-v1"  # the llm.SIGNAL_SCHEMA output contract, frozen for replay compatibility
# swing-v1: mechanical BUY filter + trend exit + 15% protective stop, sized and gated by the risk engine, paper broker.
# swing-v2: the same, with the stocks of open broker Swing/Momentum/Stellar Pick buy calls added to the candidates.
# swing-v3: stocks of surging sectors (the market pulse) are also candidates, bought while above MA50 and sold on a
#           close below MA50 (the other stocks keep the MA200 exit).
# swing-v4 (2026-10-26): no new buy within 3 days of an announced results meeting, none into an F&O short build-up
#           (both refuse entries through the entry context), and the core index sleeve (CORE_SLEEVE).
# swing-v5 (2026-10-27): the 24-hour re-buy cooldown also covers a stop-out (it only looked at our own buy orders, so a stock
#           stopped out after more than a day in the position could be bought straight back, against STRATEGY.md).
# swing-v6 (2026-10-29): a held stock is sold when the broker's Swing Trade / Momentum / Stellar Pick BUY call on it ended
#           (stop, target or profit booked) in the last day, after we bought it (HOUSE_EXIT, default on).
# swing-v7 (2026-11-13, the owner's point that positions were too small): whole shares are rounded to the count nearest the
#           position's target, at most 25% over it (src.engine.risk_engine.ROUND_UP_LIMIT), instead of always down. 10-year
#           backtest at the real fees: +281% (Sharpe 0.85) against +235% (0.78); last 3 years +133% (1.34) against +90% (1.05).
#           Fewer, larger positions and a 2.5% fee floor were tested the same day and did worse: not adopted.
# swing-v8 (2026-12-08, the owner's decision after the AI review in STRATEGY.md): the price rule decides every buy; the AI may
#           only block a rule BUY for a reason from a fixed list that it cites and quotes from the stock's filings or broker
#           call, accepted only if the quote is in the item and a second ask repeats it. It no longer adds stocks, sells, or
#           sees the chart and Yahoo company numbers, and when it is down the rule's buys go ahead. This is the 10-year
#           backtests' system (the AI there approved every rule BUY) plus the block. The old AI's code was removed the same day (git history).
STRATEGY_VERSION = "swing-v8"

# The intraday engine (a separate paper account). Recorded with every signal so results can be split by system version.
#   orb-v1: sizing borrowed from the swing settings (5% of equity), stop/target replay dropped each bar's tail, no record
#           of skipped signals, universe chosen silently (Nifty 100 file, else Yahoo top-100).
#   orb-v2: risk-based sizing with a price cap (INTRADAY_*), completed-bar replay, every signal and skip recorded, one
#           shared universe selector, opening-range integrity guard, stale positions closed at the open, and each
#           finished session's bars archived (no change to what trades: the vectorised rule is pinned to the old one).
#   orb-v3: the stocks of today's open broker Intraday buy calls are added to the scan, and a stock the broker has an
#           open SELL call on is not bought (the breakout rule itself is unchanged).
#   orb-v4: the universe is the explicit 500-stock INTRADAY_UNIVERSE (was Yahoo's top 100, since 2026-10-19), and Angel One's
#           entry checks refuse a buy within 1% of the upper circuit (since 2026-10-23) or into an F&O short build-up
#           (since 2026-10-26). Bumped 2026-10-26: those changes had gone live under orb-v3.
#   orb-v5 (2026-11-03): no entry in a trade-to-trade (BE series) stock, which cannot be squared off the same day, and ICICIPRULI
#           becomes ICICILIFE in the universe (renamed). All four intraday accounts carry both.
#   orb-v6 (2026-11-06, the owner's decision; NOT proven): the opening range is the 09:15 bar alone, signals from 09:20, stop at
#           its low, no target (out at 15:15). Screen E4a: lost less than orb-v5 on the same stock-days (+0.041% a date, t 2.7, both
#           halves) but still lost money. Fees: src.engine.costs.intraday_fees (the account's 0.03% plan).
#   orb-v7 (2026-11-12, the owner's decision: judgement on the present market, not a backtest pass; NOT proven): a breakout is
#           bought only in a stock up at least 2% on its previous close while at least 60% of the scanned stocks are up on
#           theirs, and one scan's signals are tried strongest first (was the list's order). Every other signal is recorded
#           as SKIPPED. Nor is it bought when its sector (Yahoo's, src.data.sectors) is down on the day.
#           Check on the 8-year bars: about -0.09% a trade in 2026 against -0.22% for the first five in list order.
#   orb-v8 (2026-11-16, the owner's decision; NOT tested: the 8-year bars hold only 200 large stocks): the orb-v7 rule, but
#           the scan is joined during the day by the whole NSE market's liquid movers (up 2%, Rs 5 crore traded, not near the
#           upper circuit; src.data.in_play, at most 100 a day), and the market and sector checks read all NSE stocks rather
#           than the list. The expected value is orb-v7's (no test of the added stocks exists).
#   orb-v9 (2026-11-17): orb-v8 with the market line matched to the whole-market count: 55% of all NSE stocks up (60% when
#           only the list can be read). Small caps are up less often than the ~200 tested stocks, so 60% of the whole market
#           refused days the test let through (scripts/research_breadth_calibration.py: 55% lets through the same 35% of days).
# 2026-12-18 local change for all four accounts. Check quote time, cap size at the simulated fill including
# both fees and stop slippage, and reserve all open stops against each account's daily loss budget.
INTRADAY_VERSION = "orb-v10"
# The gap-only paper strategy (its own account): a gap >= 2%, bought on the 09:30 close with no breakout. (The gap-and-go account,
# a gap plus a breakout by 10:30, ran as gapgo-v1 to v3 and was removed on 2026-11-09.)
# gaponly-v2: v1 plus the universe and Angel One entry checks of orb-v4 (bumped 2026-10-26).
# gaponly-v3: v2 plus the trade-to-trade check of orb-v5.
# gaponly-v4 (2026-11-04, the owner's decision): no entry on a day more than 10 stocks gapped up, nor in a stock up more than 3% the
# session before the gap; the refused signals stay recorded.
# gaponly-v5 (2026-11-06, the owner's decision): the stocks that qualify at 09:30 share the free cash evenly (never under 20% of
# equity each; the 0.5%-of-equity stop-loss limit still applies), instead of at most 20% each. Entries unchanged.
# gaponly-v6 (2026-11-12, the owner's decision: use the market details the bot already has; NOT proven): no entry while under 40%
# of the scanned stocks are above their previous close (a weak market), nor in a stock whose sector is down on the day.
# In the account's own record the weak-market days lost -0.86% a trade (20 trades, 5 days) against -0.19% on strong days.
GAPONLY_VERSION = "gaponly-v7"
# The news-catalyst paper strategy (its own account): a material exchange filing, read by the AI, traded long by fixed
# rules (src.news.strategy).
NEWS_VERSION = "news-v6"  # v5: v4 plus the trade-to-trade check of orb-v5; v2: gap floor 0% (was +2%), live order-book veto; v3: rule A until 12:00, filings after 14:30 roll over, no entry into an F&O short build-up; v4: rule A holds its stop within 0.6-3% instead of refusing the setup, no order-book balance veto (the spread veto stays)
# The broker-calls paper account (its own account, Rs 30,000): the broker's Intraday BUY calls, followed (src.intraday.calls).
# calls-v2 (2026-11-06): 3 positions sharing Rs 28,000 of the Rs 30,000, about Rs 9,333 each (was the shared 5 x 20%).
# calls-v3 (2026-11-12, the owner's decision; NOT proven): a call is not followed while under 40% of stocks are above their
# previous close (the regime's live breadth): a long against a falling market.
CALLS_VERSION = "calls-v4"

VERSIONS = {
    "feature": FEATURE_VERSION,
    "prompt": PROMPT_VERSION,
    "schema": SCHEMA_VERSION,
    "strategy": STRATEGY_VERSION,
}
