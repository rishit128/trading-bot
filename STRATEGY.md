# Trading Strategy (as implemented)

Defaults chosen by the builder, NOT by the account owner: review them, then change via `.env` (see `.env.example`).

The one-off research scripts named in the dated sections below were removed on 2026-10-10 once their verdicts were
recorded here; they remain in git history at commit 8284b54. The intraday audit and hypothesis scripts are kept: they
are meant to be re-run as the 5-minute archive grows.

## How the bot runs today (2026-10-16)
Everything after this section is the history of how it got here. When the two disagree, **this section and the code win**.
The server's own `.env` overrides some code defaults; both are shown.

| | Code default | Live on the server |
|---|---|---|
| Paper account (each of four) | Rs 1,000,000 | **Rs 25,000** (swing: **Rs 50,000** since 2026-12-09) |
| Swing position size | 5% of equity | **8.8%** |
| Most invested in swing | 80% | **90%** |
| Open swing positions | 10 | **15** |
| Idle cash earns | 0% | 3.5% a year (stands in for a liquid fund) |
| Everything else in the risk engine | | as the defaults: confidence >= 0.60, no top-ups, fee drag <= 4%, new buys halt at -2% on the day or -20% from peak (lapses after 30 days) |

**Swing bot** (one analysis per stock per completed daily bar, long only, paper):
1. *Candidates*, three sources, all analysed by the same AI and risk engine: (a) the **screener**: Yahoo's list of NSE stocks
   (about 1,300 after its pre-cut), kept if price >= Rs 100, average traded value >= Rs 10 crore, 200+ days of history,
   daily volatility <= 4%, price > MA50 > MA200, RSI(14) < 70 and one share fits the smallest position; ranked by **12-1 month
   momentum**, top 15; (b) **research calls**: stocks of the broker's open Swing Trade / Momentum / Stellar Pick buy calls,
   only on days the research watch is on (see "Broker research calls"); (c) the **market pulse**: stocks of industries that
   are surging today (see "Market pulse"). Held positions are always analysed.
2. *Decision*: the technical agent (AI) is shown the chart, the mechanical baseline, the stock's 12-1 momentum, the company's
   latest results and ratios, the market situation, and any research call or pulse. It follows the baseline unless the
   company data gives a concrete numbered reason; a veto-only critic may turn a BUY into a HOLD. Minimum confidence 0.60.
3. *Exits*: a 15% protective stop (broker-side) and effectively no target (+100%); the **deterministic trend exit** sells a
   held stock whose last completed close is below its 200-day average (for a pulse position: its 50-day average); the AI
   may also say SELL. A stop-out is not re-bought for 24 hours. A held stock is never bought again (no top-ups).

**Controls.** `UNIVERSE=watchlist` scans a fixed `WATCHLIST` instead of the market. Several agents would combine by role (leads
must agree, advisors confirm or veto); today there is one lead, the technical agent. The -20% drawdown halt lapses by itself
after 30 days (`DRAWDOWN_PAUSE_DAYS`) or at once with `/rebase`; `/pause` blocks all orders; `MARKET_PULSE=false` and
`TREND_EXIT` switch those features off.

**Gap-and-go was removed on 2026-11-09** (account, engine, commands and tests; see the last section): the paragraphs below describe it as it ran.
**Intraday** (three separate paper accounts, each Rs 25,000, paper only, squared off at 15:15): the opening-range breakout
(ORB, 09:30-14:00), gap-and-go (gap >= 2%, then a close above the opening range by 10:30) and gap-only (the same gap bought
on the 09:30 close: gap-and-go's control). Sized by risk (0.5% of equity per trade) under a 20% position cap, 5 positions,
no new entries after a 2% loss on the day (`INTRADAY_MAX_DAILY_LOSS_PCT`). Stepped gap-only, gap-and-go, ORB (from the next deploy: see "Paper-trading reliability"). ORB also scans
the day's open Intraday buy calls and skips a stock the broker has an open SELL call on.
A **fourth** intraday account since 2026-10-21, **news-catalyst** (Rs 25,000, paper, `NEWS_ENGINE`): trades only stocks with a
material exchange filing read by the AI, by fixed rules; see "News-catalyst intraday (News-Catalyst v1)" at the end.

**Evidence status.** No part of this is a proven edge. The 10-year studies found the entry rule adds little over holding the
stocks; only the exits and the sizing were shown to matter; the intraday rules lose after costs in every test. The AI is
judged forward only. Everything here is paper trading, never real money.

## Acceptance criteria (set before testing)
AgentSignal research (`scripts/research_signals.py`, since removed: see the note at the top), all seven required: net CAGR > 10%; Sharpe > 0.5; held-out final 3 years
Sharpe > 0.5 and CAGR > 0; Sharpe above Nifty 50 buy-and-hold; profitable in >= 60% of calendar years; max drawdown better
than -30% (relaxed from the plan's -20% up front, since no long-only Indian equity strategy avoids that through 2020);
still profitable with costs doubled.

## Evidence

### 1. AgentSignal research: 10 years, Nifty 500, Indian costs (0.12%/side), trade one day after signal
Sep 2016 - Sep 2026, today's Nifty 500 members (498 stocks), parameters fixed from the literature, last 3 years held out.

| | CAGR | Sharpe | max DD | held-out 3y CAGR / Sharpe | vs equal-weight basket (CAGR/yr, info ratio) |
|---|---|---|---|---|---|
| Nifty 50 index | 10.5% | 0.70 | -38.4% | 5.1% / 0.44 | |
| **Nifty 500 index (real)** | 12.1% | 0.78 | -38.3% | 9.1% / 0.68 | |
| Equal-weight basket of today's members | 21.5% | 1.16 | -42.7% | 20.3% / 1.13 | |
| Momentum 12-1 (top 20, monthly) | 32.7% | 1.32 | -41.3% | 28.2% / 1.06 | +11.2%, 0.80 |
| Low volatility (top 20, monthly) | 14.2% | 1.12 | -25.9% | 8.3% / 0.78 | -7.3%, -0.60 |
| Donchian 55/20 breakout | 18.1% | 1.09 | -39.6% | 18.2% / 1.04 | -3.4%, -0.36 |
| **Current trend rule, no stops** | 21.6% | 1.24 | -32.7% | 18.6% / 1.05 | **+0.2%, -0.02** |
| RSI(2) dip in uptrend | -1.2% | 0.02 | -49.1% | -6.8% / -0.31 | -22.7%, -2.28 |
| Nifty 50 above 200-day, else cash | 5.7% | 0.57 | -24.7% | 4.7% / 0.50 | |

- **Survivorship bias is about 9.4 points a year**: the equal-weight basket of today's members earned 21.5%, the real
  Nifty 500 index 12.1%. Every stock-picking number above is inflated by it; only differences from the basket (same bias) mean anything.
- Pre-declared checklist: only low volatility passed all seven, but against the same-bias basket it *lags* by 7.3 points a
  year, so that pass is an artefact of the bias. Momentum, Donchian and the trend rule failed the drawdown rule.
- Reading: **the bot's entry rule adds nothing over just holding the stock universe** (+0.2%/yr) beyond a shallower
  drawdown. Momentum is the only candidate with relative outperformance (+11%/yr, held-out +8%/yr) but its risk-adjusted
  edge disappears out of sample (held-out Sharpe -0.07 vs the basket) and it is not survivorship-safe. Nothing here is a proven edge.

### 2. Exit study: why the original 2%/5% bracket lost money (Nifty 50, Oct 2017 - Sep 2026, event simulator, Indian costs)
Same entry rule, same stocks (45 usable), 5% positions, max 10 open; halves split at 2022-04-07.

| Exit style | Full | 1st half | 2nd half | trades | max DD | Sharpe |
|---|---|---|---|---|---|---|
| Original: 2% stop / 5% target / 10 days | -20.2% | -20.2% | -13.0% | 1,951 | -20.4% | -0.73 |
| 8% stop / 20% target / 60 days | +55.4% | +31.7% | +12.2% | 606 | -13.1% | 0.71 |
| Trend exit only, no stop or target | +133.9% | +58.6% | +34.1% | 179 | -18.7% | 0.88 |
| **8% protective stop + trend exit (now the default)** | **+143.2%** | +60.6% | +36.8% | 204 | -16.4% | 0.94 |
| 8% / 20%, no time limit | +59.1% | +30.4% | +22.7% | 450 | -13.8% | 0.74 |

The last two rows were added after seeing the first three, to mirror what the live bot can do (no time exit; broker-side
stop). The ordering (tighter is worse) held in both halves and is a comparison inside one fixed set of stocks, so
survivorship bias does not explain it.

Failure analysis of the original exits (P&L in Rs on a Rs 10 lakh account): 1,243 stop-outs averaged -2.37% and cost
Rs 1.30M; 548 targets averaged +4.30% and earned Rs 1.03M; 996 trades lasted 2 days or less (-Rs 393k); stops hit after a
**median of 1 day** (inside normal 2-4% daily noise). The bot's own -20% drawdown limit then halted it in 2022 for good.
Zero-cost the original still only made +7.9%: costs (~0.24% round trip on ~3,700 trades) did the rest.

### 3. Earlier one-year tests
- India, trend rule with the old 2%/5% exits, Nifty 50: -6.96% with costs, -2.44% without; Nifty 500: -12.47% / -5.81%.
- US, AI technical agent, 5 stocks, 420 signals, 2025-09 to 2026-09, old exits: -0.02%, 28% win rate vs 28.6% break-even.

## What is and is not established
- **Established:** tight 2%/5% exits destroyed value in every window tested; a wide protective stop with a trend exit is
  far better on the same entries in both halves of 9 years.
- **Not established:** any edge from the entry signal; anything about the AI agent on Indian stocks (all Indian evidence
  uses the plain rule as a stand-in); results without survivorship bias; live behaviour (circuit limits, real fills).
- The exit change does not make this a validated strategy. Still paper / dry run only, never real money.

## Round 2 research (2026-09-21) and the ranking change
Ten years of Nifty 500 daily data, same pre-declared rules as `scripts/research_signals.py`. Excess is CAGR over an equal-weight basket of the same stocks (which carries ~9 points/yr of survivorship bias).
- Current trend rule: +0.1%/yr excess. Adds nothing over holding the basket.
- 12-1 momentum, top 20 monthly: +11.2%/yr excess, information ratio 0.80, +7.9%/yr in the last 3 years. Max drawdown -41% (fails the -30% rule).
- 6-1 momentum: +8.3%. Trend rule + beats Nifty over 6m: +0.6%. Trend rule + Nifty>200d regime filter: -4.7% (drawdown -29%). 12-1 + regime filter: +4.0%.
- **Change made:** the scanner now ranks by 12-1 month momentum instead of risk-adjusted 3-month momentum. Not proven; watch the paper results.
- Not tested: results-date and delivery-% filters (need historical NSE data that Yahoo does not provide).

## Round 3: delivery percentage (2026-09-21, only ~3 years of data: 2023-09 to 2026-09)
Filter: 20-day average delivery % above the day's cross-sectional median. Compared with the same-window equal-weight basket (21.2% CAGR).
- Momentum 12-1: 30.3% CAGR, Sharpe 1.12, max DD -33%. **With the delivery filter: 35.3%, Sharpe 1.54, DD -27%** (excess +14.1%/yr; last year +18.2%).
- Trend rule: 19.5% -> 17.6% with the filter. No help.
- One short window, one bull-market regime, single test: promising, **not proven**, and NOT wired into the bot. Re-run `scripts/research_delivery.py` as the cache grows before using it.

## Intraday opening-range breakout (2026-09-21)
Rule (`src/intraday/strategy.py`, parameters fixed in advance, not tuned): long only; opening range = first 15 minutes; buy when a 5-minute bar closes above the range high, above VWAP, with volume >= 1.5x average, 09:30-14:00; stop = range low; target = 2x risk; everything closed by 15:15 IST; one trade per stock per day; risk 0.5% of equity per trade, at most 5 positions, 2% daily loss halt. Runs in its own paper account (`intraday.db`).
- **Backtest** (`scripts/backtest_intraday.py`, Nifty 100, Yahoo's last 58 trading days, costs + 0.05% slippage): 290 trades, win rate 36%, **-11.2%**, Sharpe -6.3, 28% profitable days, negative in both halves. Stops lost ₹189k, targets made ₹75k, fees ₹33k.
- Sample is one ~3-month regime, so this is not final, but there is no evidence of an edge. Not tuned afterwards on purpose (tuning on 58 days would just fit noise). The engine is paper-only to gather live evidence.

## Intraday: confidence-scaled sizing and shared budget (2026-09-22)
*Superseded 2026-09-28: the intraday engines have their own `INTRADAY_*` settings and size by risk, not by this scheme (see "Intraday audit and Phase 0 repairs").*

Same idea as the swing risk engine: the ORB rule has no AI confidence, so `Setup.strength` stands in for it (0.0 at the
minimum required volume surge of 1.5x average, 1.0 at 2x that or more). Position size scales linearly from
`MIN_POSITION_PCT` to `MAX_POSITION_PCT` of equity by that strength (`src/intraday/strategy.position_size`), replacing
the old fixed risk-per-share sizing. `IntradayEngine` now reads `max_open_positions`, `min_position_pct` and
`max_position_pct` from the same `.env` settings as the swing bot, so both accounts share the Rs 20,000 budget, 5-position
cap and 10%-25% sizing range set on 2026-09-22. Its own account (`intraday.db`) is separate and never mixed with swing.

## AI agent backtested on Indian history for the first time (2026-09-22)
Every prior result in this file used the plain mechanical rule as a stand-in for the AI. `scripts/backtest_ai_agent.py`
instead replays the REAL `TechnicalAgent` + `LLMClient` (real OpenRouter calls, the exact production prompt) against
point-in-time Indian daily data, monthly rebalance (not daily, to keep API calls bounded), no lookahead. Single runs,
not pre-registered like `scripts/research_signals.py`; today's Nifty 50/100 membership (survivorship bias applies).

| Run | AI-filtered CAGR | Mechanical-only CAGR | Hold-everything CAGR | AI vs mechanical | AI approval rate |
|---|---|---|---|---|---|
| Nifty 50, 1y, 163 calls | -5.4% (Sharpe -0.58) | -6.0% | **+9.3%** (Sharpe 0.73) | +0.6%/yr | 96% |
| Nifty 100, 2y, 251 calls | -8.0% (Sharpe -0.55) | -7.1% | **+20.4%** (Sharpe 1.36) | -0.9%/yr | 97% |

**Findings:**
1. The AI adds no value over the mechanical filter it sits on top of -- it approved 96-97% of everything shown to it,
   effectively rubber-stamping the rule rather than exercising independent judgment.
2. Both the AI-filtered and mechanical-only portfolios badly lagged simply holding every liquid stock equally, by
   ~15-28 points/yr in both runs. This is a materially worse result than the 10-year study's "roughly zero edge" (this
   file, above): over the last 1-2 years specifically, the entry filter (trend-consistency + 12-1 momentum, the current
   live combination) actively hurt versus doing nothing clever.
3. Caveat: this tests the CURRENT live filter combination, not pure 12-1 momentum alone (which showed a real edge over
   10 years in the Round 2 research above). The trend-consistency filter (price > MA50 > MA200, RSI < 70) may be the
   part hurting recent results, not the momentum ranking itself -- not yet isolated.

Reusable, cached results: `research_cache/ai_backtest_signals.json` (re-running the script does not re-spend API calls
on symbol/date pairs already scored). Raw logs: `logs/ai_backtest_full.log`.

**Decision:** the AI stays -- this project is an AI trading bot, not a rule-based one. The fix under consideration is a
richer prompt (inputs the mechanical filter doesn't already see, so the AI has a genuine reason to disagree) and/or
testing pure 12-1 momentum as the candidate list instead of the current trend+momentum combination.
*Resolved 2026-10-09: the prompt was redesigned to add company and market data (see "The AI's job, redesigned"), and the
historical AI backtest described here was removed because an AI cannot be fairly replayed on past dates.*


## Live-configuration backtest (2026-09-25): the numbers that match the account actually running
Everything above was measured on a Rs 10 lakh account with 10 positions of 5%, and most of it on the plain trend rule.
The paper account is Rs 20,000 with 5 positions of 10-25%. `scripts/backtest_live_config.py` now runs the live pieces
themselves (the scanner's own `screen_symbol` filter and 12-1 momentum ranking, the affordability rule, the risk engine
with the live limits, 8% stop + MA200 trend exit, no time exit, the paper broker's fees and slippage) on Nifty 500 daily
bars, 2017-10 to 2026-09. The AI is a constant approval confidence of 0.75. Today's members only: survivorship bias
inflates every stock-picking row; the equal-weight basket of the same stocks carries the same bias.

**Two defects found and fixed by this exercise**
1. The -20% drawdown halt was permanent. The account first fell 20% on 2018-03-23, the halt engaged and it never bought
   again: the "9-year result" of -24.7% was six months of trading plus 8.5 years in cash. It now lapses after 30 days.
2. The scanner ranked and sent to the AI stocks the account could never buy (DIVISLAB, APOLLOHOSP at ~Rs 9,000 against a
   Rs 2,000-5,000 position budget); every live fill so far was a stock under Rs 1,600. It now keeps only stocks where
   one share fits in the smallest position (`ScreenConfig.affordable_pct`).
(Also fixed: the simulator filled buys in alphabetical order, not rank order, and cut the calendar to the shortest history.)

**Full period, 2017-10 .. 2026-09, halt with 30-day pause**

| Setup | Return | CAGR | Max DD | Trades | Win | Avg trade | Profit factor |
|---|---|---|---|---|---|---|---|
| **Live: Rs 20,000, 5 positions, 10-25%** | +171% | 12.0% | **-44.6%** | 184 | 22% | +5.2% | 1.43 |
| Live limits on Rs 10 lakh | +276% | 16.2% | -40.6% | 182 | 23% | +6.4% | 1.61 |
| Research setup: Rs 10 lakh, 10 x 5% | +194% | 13.0% | -23.4% | 379 | 26% | +6.3% | 1.80 |
| Nifty 50 buy and hold | +133% | 10.1% | -38.4% | | | | |
| Equal-weight basket, same stocks | +534% | 23.3% | -45.8% | | | | |

**Last 3 years (2023-09 .. 2026-09), with the delivery filter (the live default)**: live Rs 20,000 +64% (18.3%/yr, Sharpe
1.04, DD -17%); live limits on Rs 10 lakh +84%; research setup +44%; basket +77%; Nifty 50 +17%.

**Exit variants, live Rs 20,000 account, full period** (a diagnostic, not a tuned choice): 8% stop (default) +171%,
DD -44.6%, win 22%; 15% stop +255%, DD -36.8%, win 33%; no stop (trend exit only) +350%, DD -35.5%, win 39%, PF 2.06.
The 8% stop is too tight for the volatile momentum stocks the ranking picks; it converts many later winners into small
losses. Not changed automatically: one dataset, and a broker-side stop also guards against data outages and gaps.

**What this says**
- The live setup is not safe as configured: a -45% drawdown against a 20% halt (the halt stops new buys but cannot stop
  five 10-25% positions gapping down, and each pause rebases the peak). The 10 x 5% research sizing halves the drawdown
  (-23%) for a similar return. A Rs 20,000 account cannot hold 10 x 5% of most listed stocks (5% is Rs 1,000), which is
  the real cost of the small account.
- Fees are material: 3-8% of capital over the test on Rs 20,000 (the fixed Rs 15.93 charge per sale), against 1-2% on Rs 10 lakh.
- The entry ranking plus these exits beats the Nifty 50 but not the equal-weight basket of the same stocks in either window.
  Together with the earlier findings, there is still no evidence of an edge from the entry signal itself.
- Trade counts: about 20 a year on the live setup. Win-rate gates over a 4-week paper run cannot mean anything.

**Decision taken 2026-09-25 (after the sizing x stop grid below), applied to the live configuration**
- Sizing: 10 positions of a flat 5% (the code defaults; the `.env` overrides of 5 positions at 10-25% were removed).
  Concentration is the largest single driver of drawdown: 5 large positions lost more in every period at every stop
  width. 10 x 5% is the only setup with a drawdown near the 20% risk limit (about -23%) and it has the same return per
  unit of drawdown as the others.
- Stop: 15% (was 8%). Wider was better in nearly every setup and both halves; "no stop" scored highest but a stop is kept
  as a safety net against gaps and outages, and 15% captures most of the gain. The MA200 trend exit is the actual exit.
- Positions already open keep the 8% stop they were opened with.

| Full period, Rs 20,000 | 8% stop | 15% stop | no stop |
|---|---|---|---|
| A: 5 positions, 10-25% | +171% (DD -45%) | +255% (-37%) | +350% (-36%) |
| B: 8 positions, flat 10% | +331% (-37%) | +338% (-39%) | +361% (-34%) |
| C: 10 positions, flat 8% | +324% (-36%) | +351% (-35%) | +444% (-35%) |
| **D: 10 positions, flat 5% (chosen)** | +137% (-23%) | **+158% (-27%)** | +201% (-23%) |

Both halves (2017-10..2022-03 and 2022-03..2026-09) agree on the ordering by stop width; first-half returns are much lower
than second-half in every row (the 2018 small-cap bust and 2020 crash against the 2022-26 rally), so read them as a range.
Caveats: one dataset, survivorship bias, the AI is a constant stand-in, and the differences between neighbouring cells are
within what a different sample could reverse; the choice rests on the consistent direction, not on any single cell.

**Fee-drag rule (2026-09-25).** The first live cycle on the new sizing opened a one-share Rs 363 position: with the fixed
Rs 15.93 charge per sale its round trip costs ~4.6%. The risk engine now refuses a buy whose round-trip fees exceed
`MAX_FEE_DRAG_PCT` (default 4%, roughly a Rs 425 minimum position on Indian delivery costs). Backtest on the Rs 20,000
account (10 x 5%, 15% stop): no cap +158%, 5% cap +158%, **4% cap +158% (identical trades)**, 3% cap +142%, 2% cap -19%
(it starves the account of trades). So 4% costs nothing in the tested history and only blocks the degenerate case;
tighter caps do measurable harm.

## Learning from history and mistakes

The bot learns from **every** decision it analyses, not only the trades it took (a HOLD that then rallied is as informative as
a BUY that failed):

1. **Label outcomes** (`src/learning/outcomes.py`, once a day after a cycle, or `scripts/label_outcomes.py`). For each analysed
   stock-session: entry at the next open, exit `LEARNING_HORIZON` (60 since 2026-09-26; was 20) sessions later, plus the worst dip and whether the
   protective stop would have been hit. Only matured sessions are labelled; nothing looks ahead.
2. **Setup memory (REMOVED 2026-10-09: it failed its walk-forward test, see below; kept here as the record).** "How did setups like
   this one (trend shape, RSI, ADX, volume) turn out, across all stocks?" Guardrails: silent below `LEARNING_MIN_SAMPLES`
   (30) independent observations; one observation per stock per week; results net of a 0.35% round-trip cost; it always
   shows the win rate of all comparable setups beside the matched one, so the market drifting up is not mistaken for an edge;
   it backs off from fine to coarse labels until enough data exists. The learning step can only nudge confidence by
   `LLM_MAX_ADJUST`; the risk engine is untouched.
3. **Mistake report** (`scripts/analyze_mistakes.py`): read-only. BUY vs HOLD forward returns with 95% intervals, confidence
   calibration, worst BUYs, biggest missed gains; groups too small to judge are marked insufficient.

Nothing here retunes settings automatically: that would fit noise. Today only items 1 (outcome labels) and 3 (the mistake
report, and the weekly Telegram comparison of the rule's picks the AI bought with those it passed) remain.

### Feature study on 10 years of Nifty 500 (`scripts/research_features.py`, report only)

Six indicators, five quintile buckets each, 20-session net excess return over the same-date universe average, edges from
2017-2021, tested on 2022-2026, pre-declared bar |t| >= 3 in both periods (30 buckets examined). Result: **2 of 30 pass**:
ADX above ~35 (+0.5% / +0.6% per 20 sessions, t 3.6 / 4.2) and 6-month momentum above ~37% (+0.9% / +0.7%, t 7.3 / 5.8).
RSI, volume ratio, distance from the 50-day average and ATR% do not pass. Caveats: today's index members only (survivorship
flatters momentum), and the effects are small next to the 15% stop. Momentum is already what the scanner ranks by; ADX is a
lead worth a proper backtest, not a rule change. Nothing was adopted.

### Intraday ORB: can it be fixed? (`scripts/research_intraday.py`, 2026-09-25)
Six pre-declared one-idea variants (entries only until 11:00, 1R target, narrow range, 3x volume, market-breadth gate, no
extended breakouts) on the cached last 59 days of Nifty 100 5-minute bars. Candidate bar: >= 100 trades, positive in BOTH
halves, expectancy > +0.10% per trade, still positive with slippage doubled. **None passed; every variant lost in both
halves** (about -0.25% per trade, -0.35% with doubled slippage). Before slippage the rule's gross edge is about -0.05% per
trade: there is nothing to filter, and costs (~0.11% fees + 0.10% slippage per round trip) turn zero into a steady loss.
Live paper so far agrees (19 trades, -1.7%). Conclusion: tuning this rule is not the answer.

## Does the entry rule beat holding the stocks? Two more pre-declared tests (2026-09-26)
Both use the live configuration (Rs 20,000, 10 positions, flat 5%, 15% stop, MA200 trend exit, delivery filter as in
the live default), Nifty 500 daily bars (today's members, so survivorship bias inflates every row equally with the
basket), a constant 0.75 AI stand-in confidence, and the same four gates fixed before running: beats the equal-weight
basket net of costs; positive in both halves; positive at 2x slippage; at least 40 trades. Scripts:
research_entry_filters.py and research_price_floor.py (removed 2026-09-26 after the tests failed; these tables are the record). Neither simulator models circuit limits.

**1. Extra entry gates (ADX >= 35, 12-1 momentum > 0, both).** 0 of 9 candidate x window combinations passed.

| Window | Basket | Baseline | ADX>=35 | Mom>0 | Both |
|---|---|---|---|---|---|
| Full, 2017-10..2026-09 | +534.7% | +156.6% | +178.5% | +153.8% | +153.3% |
| Last 3y | +77.4% | +65.6% | +13.0% | +65.6% | +13.2% |
| Last 3y + delivery | +77.4% | +48.9% | +18.8% | +47.8% | +19.1% |

ADX>=35 improves trade quality over the full period (win rate 33%->42%, profit factor 2.02->2.46) but is far worse over
the last 3 years and turns negative in the second half. The momentum floor is close to a no-op: the scanner already ranks
by that momentum, so nearly every candidate has positive 12-1 momentum. Conclusion: the entry rule is not the fix.

**2. Lower price floor (Rs 100 -> Rs 50 / Rs 30).** Prompted by liquid low-priced PSU stocks such as NBCC (Rs 82, Rs 37cr/day,
1.5% daily volatility) and IRFC (Rs 80, Rs 57cr/day, 1.0%), which pass every filter except the price floor. 0 of 6
combinations passed.

| Window | Basket | Rs 100 (live) | Rs 50 | Rs 30 |
|---|---|---|---|---|
| Full | +534.7% | +156.6% | +183.1% | +193.9% |
| Last 3y | +77.4% | +65.6% | +45.9% | +47.9% |
| Last 3y + delivery | +77.4% | +48.9% | +45.6% | +47.7% |

A lower floor helps over the full period and hurts over the last 3 years, so the effect is not stable. Left at Rs 100.
Sub-Rs 20 stocks were deliberately not tested: circuit-limit risk is unmodelled and grows as price falls.

**Reading both together.** The bot holds at most 10 names; the basket holds everything, so in a broad rally any
concentrated rule lags it whatever the filter. Filters change which trades are taken, not that structural gap. Further
tests should also report Sharpe and maximum drawdown next to "beats the basket".

## Sector strength and market breadth as entry gates (2026-09-26)
research_sector_breadth.py (removed 2026-09-26 after the test failed), same live configuration, universe and four gates as above, plus Sharpe and maximum
drawdown reported (not gated). Three variants fixed in advance: sector strong (its NSE "Industry" group's 6-month return
beats the universe's), sector strong + stock leads its group, and breadth >= 50% (at least half of stocks above their own
200-day average). Sectors are NSE's 20 coarse industries as labelled today. **0 of 9 combinations beat the basket.**

| Window / variant | Return | Sharpe | Max drawdown |
|---|---|---|---|
| Full: basket | +534.7% | 1.23 | -45.8% |
| Full: baseline / sector strong / +leader / breadth | +156.6% / +169.7% / +166.9% / +160.5% | 1.00 / 1.09 / 1.07 / 1.18 | -26.7% / -26.6% / -24.7% / -18.1% |
| Last 3y: basket | +77.4% | 1.19 | -21.2% |
| Last 3y: baseline / sector / +leader / breadth | +65.6% / +41.7% / +38.0% / +47.2% | 1.42 / 1.03 / 0.95 / 1.30 | -13.5% / -13.3% / -15.7% / -10.1% |
| Last 3y + delivery: baseline / sector / +leader / breadth | +48.9% / +50.6% / +39.1% / +47.2% | 1.31 / 1.41 / 1.16 / 1.39 | -13.8% / -8.0% / -10.7% / -10.7% |

Sector strength is inconsistent (slightly better over the full period, worse over the last 3 years without the delivery
filter, better with it). The breadth gate is a defensive filter: it kept the full-period return about the same while cutting
maximum drawdown from -26.7% to -18.1% and lifting Sharpe from 1.00 to 1.18, but over the last 3 years it gave up return
and Sharpe (1.42 -> 1.30) and sat out most of the second half (+0.0%). Read as a lead, not a result: the risk-adjusted bar
was not declared beforehand, so it cannot be adopted on this run. Note the baseline already beats the basket on Sharpe and
drawdown over the last 3 years (1.42 vs 1.19, -13.5% vs -21.2%) and only trails on raw return.

## Idle cash and the cash sweep (2026-09-26)
**Finding.** 10 positions x 5% caps the bot at ~50% invested. On the 9-year Nifty 500 run it was 45% invested on average
(all 10 slots full 84% of days; ~97 stocks pass the scanner on a typical day, so capacity, not candidates, is the limit),
and the simulator paid nothing on the rest. Fees were ~23% of starting capital over 9 years on Rs 20,000 (the fixed
Rs 15.93 charge per sale on Rs 1,000 positions). Exploratory exit/sizing variants (20% stop, no stop, no target, 16
positions, 8 x 10%) each helped one window and hurt the other; removing the +100% target hurt both. Exits left as they are.

**Change.** `CASH_YIELD_PCT` (default 0 = off): idle paper cash earns that annual rate, standing in for a liquid mutual
fund held outside demat (no DP charge or STT on redemption; instant redemption up to Rs 50,000). Implemented in the paper
broker (credited per elapsed day, before every cash movement, included in the ledger reconciliation), the backtest
simulator and the holdout reserve (so their drift stays like for like). `--report` now also shows the invested share,
interest earned, the max drawdown so far and the Nifty 50 over the same period.

**Test** (`scripts/research_cash_sweep.py`, pre-declared; judged at a deliberately low 3.5%): must beat the no-sweep run on
return, Sharpe and drawdown on every window and stay positive at 2x slippage. **Passed on both universes, every window.**

| Universe / window | No sweep | Sweep 3.5% | Basket |
|---|---|---|---|
| Nifty 500, full | +156.6%, Sh 1.00, DD -26.7% | +183.8%, 1.12, -23.5% | +534.7%, 1.23, -45.8% |
| Nifty 500, last 3y | +65.6%, 1.42, -13.5% | +73.9%, 1.57, -12.8% | +77.4%, 1.19, -21.2% |
| Nifty 500, last 3y + delivery | +48.9%, 1.31, -13.8% | +55.2%, 1.50, -11.5% | +77.4%, 1.19, -21.2% |
| All NSE, full | +159.2%, 0.98, -31.3% | +194.6%, 1.13, -27.4% | +474.7%, 1.15, -60.3% |
| All NSE, last 3y | +40.4%, 0.95, -19.8% | +48.4%, 1.09, -18.9% | +54.0%, 0.85, -30.7% |
| All NSE, last 3y + delivery | +50.4%, 1.28, -13.4% | **+69.8%, 1.64, -11.2%** | +54.0%, 0.85, -30.7% |

Not modelled: tax on fund gains, a varying rate, a one-day redemption delay. At 5% the full-period NSE return is almost
identical to 3.5% (sizing follows equity, so trades differ): the effect is robust, the exact number is not.

**Universe matters.** The live scanner covers all ~2,300 NSE stocks; every earlier test used today's Nifty 500. On the
full NSE list the basket is weaker (last 3y +54.0%, Sharpe 0.85, vs +77.4%, 1.19 on the Nifty 500) and the live setup
with the delivery filter and the sweep beats it outright, on raw return as well. That is the first window in which the
bot beats the basket on every measure; it is one window, and delisted stocks are still missing (survivorship remains).
Earlier "fails vs the basket" results were measured on the Nifty 500 and should be re-read with this in mind.

## The three entry-side tests re-run on all NSE stocks (2026-09-26)
Same scripts and pre-declared gates, `--universe nse` (2,317 stocks, the list the live scanner actually scans), no cash
sweep (so they compare with the Nifty 500 runs above). Basket: full +474.7%; last 3y +54.0% (Sharpe 0.85, DD -30.7%).

| Variant | Full 9y | Last 3y | Last 3y + delivery (live setup) |
|---|---|---|---|
| Baseline (live scanner) | +159.2% | +40.4% | +50.4% |
| ADX >= 35 | +110.1% | +23.8% | +18.3% |
| 12-1 momentum > 0 | +117.2% | +40.4% | **+59.0% (passes all 4)** |
| ADX >= 35 and momentum > 0 | +89.5% | +23.8% | +21.0% |
| Price floor Rs 50 | +100.5% | +45.3% | +40.1% |
| Price floor Rs 30 | +125.6% | +51.7% | +44.5% |
| Sector strong | **+213.1%** (Sh 1.20, DD -22.6%) | **+61.6% (passes all 4)** | +33.2% |
| Sector strong + stock leads | +128.8% | **+62.0% (passes all 4)** | +52.2% |
| Breadth >= 50% | +81.4% | +29.8% | +30.0% |

**Every variant fails the pre-declared rule** (pass on every window). Four single-window passes, each contradicted in
another window. The universe changes the answers: ADX >= 35 helped the full period on the Nifty 500 and hurts
everywhere on NSE; the lower price floor helped the full period on the Nifty 500 and hurts it on NSE; the breadth gate's
drawdown benefit on the Nifty 500 is gone on NSE (worse in every window). Sector variants are confounded: only 737 of
2,317 stocks carry an NSE industry label (Total Market list), so they also restrict the bot to larger, liquid stocks.
Nothing changed in the live configuration. Conclusion stands and is now firmer: price-derived entry filters are
unstable across universes and periods; further entry work needs genuinely new information (results calendar, insider
and corporate disclosures), not more transformations of price.

## Free-data inventory for Indian equities (Step 4, Phase 0; 2026-09-26)
Probed NSE's public JSON endpoints (www.nseindia.com/api/...) with a few dozen paced requests. They answered without
a session cookie; 5 of 5 repeated calls succeeded. The homepage returned 403, so NSE's terms of use could not be read
from here: check them before relying on these endpoints in the running bot.

| Data | Endpoint | Free? | History | Verdict |
|---|---|---|---|---|
| Board meetings (results dates) | corporate-board-meetings | yes | back to at least 2012 | **Best source.** Purpose field says "Results"/"Financial Results"; results meetings are announced a median 8-10 days ahead, 99-100% at least 2 days ahead, and the intimation timestamp is recorded, so "results within N days" can be backtested with no lookahead |
| Upcoming meetings | event-calendar | yes | forward-looking | For the live bot: which stocks report in the next days |
| Insider trades (SEBI PIT) | corporates-pit | yes | 2016 to Jan 2026 | **Gap:** Jun-Aug 2026 return 0 rows though Jan 2026 has 720. Fine for a historical event study, not yet reliable for live use |
| Announcements | corporate-announcements | yes | back to at least 2017 | ~13,000 a month, mostly routine ("Trading Window", meeting notices). Text for a later AI-reading experiment; noisy |
| Corporate actions | corporates-corporateActions | yes | back to at least 2017 | Dividends, splits, bonuses with ex-dates |
| Quarterly results figures | corporates-financial-results | inconsistent | - | 0 rows recently, 41 in Sep 2021, 1,642 in Sep 2017: unreliable, do not build on it |
| Bulk / block deals | historical/bulk-deals | no | - | Returns a web page, not data; a snapshot endpoint gives today only |

Next: the results calendar is the one to test first (point-in-time, deep history, forward-looking live feed).

**NSE terms of use (read 2026-09-26, www.nseindia.com/static/nse-terms-of-use). This overrides the "Next" line above.**
They state: "User is prohibited to conduct any systematic or automated data collection activities (including scraping,
data mining, data extraction and data harvesting)"; content may not be "stored ... in an electronic retrieval system
... without prior written permission of NSE"; and the data may not be used "for any gaming, virtual trading or
simulation activities under any circumstances whatsoever". So the results-calendar feature must NOT be built on NSE's
website API without NSE's permission. The same terms already bear on existing code that downloads from NSE websites
automatically: the daily delivery bhavcopy (src/data/delivery.py, nsearchives.nseindia.com) and the NSE equity list
(src/data/india.py, archives.nseindia.com); and the whole project is a paper-trading simulation. Index constituent
lists come from niftyindices.com (NSE Indices Ltd), whose terms were not checked. Not legal advice: the user decides.
Compliant routes: files the user downloads by hand from NSE and gives to the bot; a licensed data vendor or NSE's own
data products; a broker API whose terms allow this use; or written permission from NSE.
**Done (2026-09-26):** the bot and every research script now read NSE files that a person downloads in a browser into
`nse_files/` (NSE_FILES_DIR; git-ignored; mounted read-only in Docker): the stock list (EQUITY_L.csv, fallback
ind_nifty500list.csv), the index lists, and the daily bhavcopy files. No code downloads from nseindia.com or
niftyindices.com any more (a test enforces it). Startup refuses to run the whole-market scan without the stock list and
says what to download; the delivery filter switches off, with a warning, when its newest file is over 7 days old (it
used to keep ranking on whatever data it last had). Stored NSE content was deleted from research_cache. Cost: the
delivery filter, which helped the live setup in the NSE tests, now needs a file saved by hand each trading day. The
"virtual trading or simulation" clause still concerns the project as a whole; only a licensed source or NSE's
permission settles that. The results-calendar test is on hold for the same reason.
**Revised the same day:** a daily hand-saved file is not workable, so the stock list now comes from Yahoo Finance's NSE
screener automatically (same source as every price; checked on 2026-09-26 to cover all 2,317 NSE EQ-series stocks,
pre-cut to stocks trading at least half the liquidity floor). A hand-saved EQUITY_L.csv still takes priority; the
intraday universe is a saved Nifty 100 list or else the 100 most-traded stocks by value (Yahoo). The delivery filter has no permitted automatic
source and is now OFF by default (DELIVERY_FILTER=false). Yahoo's screener also gives a next-results date for ~82% of
liquid stocks: a possible live-only source for the results-calendar idea, with no history to backtest it on.

## Experiment 1: which live rule destroys the momentum edge? (2026-09-26)
`scripts/research_decomposition.py` walks from pure 12-1 momentum to the live setup one rule at a time, in the event
simulator with fees and slippage, on all NSE stocks. Benchmark: an equal-weight basket of the INVESTABLE universe (price
>= Rs 100, >= Rs 10 crore/day, known the day before): +318.5% full period (Sharpe 0.94), +56.9% last 3 years (0.89).
Earlier tests used every listed stock, including ones the bot can never trade (+474.7%), which overstated the bar.

Chain at Rs 10 lakh, 10 x 10% (fully invested). CAGR / Sharpe, full period | last 3y:
- S0 pure momentum, monthly top 10: 21.2% / 0.81 | 10.5% / 0.49 (max DD -48% | -44%)
- S3 + uptrend, RSI < 70, volatility <= 4% filters (monthly): 22.7% / 0.91 | 23.2% / 0.89
- S4 live holding rule (daily buys, MA200 exit): 18.0% / 0.79 | 15.4% / 0.66
- S7 + 15% stop, +100% target, halts = the live rules at full size: **21.1% / 0.95 | 24.0% / 0.97** (basket 17.6% | 16.4%)
- S8 the live account (Rs 20,000, 10 x 5%): 11.0% / 0.95 | 10.9% / 0.86 (max DD -31% | -20%)

**Reading.** The live rules, fully invested, beat the investable basket in both windows (+3.5% and +7.6% a year) at equal
or better Sharpe. The live account keeps the Sharpe but earns half, because it is half in cash (the cash sweep recovers
part of this); the small account's fixed per-sale charges and the affordability rule cost the rest.

**Leave-one-out and confirmation.** In the chain, dropping the uptrend filter or the RSI cap met the pre-declared
"harmful" rule. A stricter confirmation, declared before running (live account, both universes, both windows, both
halves, 2x slippage, drawdown within 5 points), **overturned both**: without the uptrend filter the live account trades
three times as often and CAGR falls 11.0% -> 3.1% (max DD -49%); dropping the RSI cap helps on NSE and on the Nifty 500
full period but hurts the Nifty 500 last 3 years (17.8% -> 10.1%, Sharpe 1.39 -> 0.83). **Nothing changed.** Lessons:
judge rule changes at the live account size and on both universes, never only at a research account; compare with the
investable basket.

## Learning memory horizon: 20 -> 60 sessions (2026-09-26)
The decision memory judged similar setups by their 20-session outcome, but live-setup trades are held far longer. On the
backtest's live-setup trades (Rs 20,000 account, 2017-2026): median hold 74 sessions (all NSE) and 65 (Nifty 500). How
well each forward window ranks the trades' real results (rank correlation): 5 sessions +0.30 / +0.44, 20 sessions
+0.53 / +0.62, **60 sessions +0.66 / +0.69**. LEARNING_HORIZON is now 60 (the outcome labels already record 5, 20 and
60; any other value is refused). Cost: 60-session outcomes take ~3 months to mature, so the memory stays silent longer.


## Intraday audit and Phase 0 repairs (2026-09-28, system version orb-v2)
A from-scratch review of the intraday engine (`scripts/audit_intraday.py`, `src/research/intraday_audit.py`; 5,800
stock-sessions of Nifty 100 5-minute bars, 2026-07-07..09-25). **The rule has no edge**, and the previous live and paper
evidence was not measuring what it claimed.

**Edge.** Live rule: 2,622 trades, gross -0.048% / net -0.254% per trade (±0.03%). Entering at a RANDOM time with the same
stop, target and exits: gross -0.066% / net -0.272%. The signal's edge over random is +0.018% per trade: noise. VWAP adds
nothing (identical trades), and the volume filter does not help (dropping it: gross -0.032%). No entry-time, volume,
gap, breadth or range bucket is profitable net of costs. Costs (~0.106% fees + 0.10% slippage per round trip) turn a
zero-edge rule into a steady loss. Today's low signal count is the market, not a fault: 6 to 11 breakouts against a
historical median of 47 a day.

**Defects found and repaired (orb-v1 -> orb-v2).**
1. *Paper stop/target replay dropped almost every bar's range.* Each check consumed the bar in progress, so a stop breached
   later in that bar was never seen (only each bar's first ~20 seconds were checked). Now every bar after the buy is
   replayed in full: the forming bar is examined but only marked checked once finished (`PaperBroker._settle_exits`; also
   the swing account's stops). Effect on the sample's average was small (-0.050% vs -0.048%), but the protection was
   weaker than documented.
2. *Sizing borrowed the swing 5%*, so a Rs 20,000 account could not buy any stock above Rs 985: 63% of the backtest's
   signals were silently skipped and burned the stock for the day. Intraday now has its own `INTRADAY_*` settings, sized
   by risk (0.5% of equity per trade) under a 20% position cap, cash only; a skip is explained and recorded.
3. *The traded universe was not the tested one*: live used Yahoo's top 100 by traded value, which shares 44 names with the
   Nifty 100 (it adds recently listed stocks). One selector (`src/intraday/universe.py`) now serves the engine and the
   scripts, records its source daily, and labels the fallback. The scripts had also lost their symbol loader.
4. *No record of skipped signals*: `intraday_signals` and `intraday_universe` now store every breakout, its outcome and
   its reason.
5. *No guard for a broken opening range* (a missing or late first bar builds the range from the wrong bars): such stocks are
   skipped. Bars from a previous session are never traded. A position left over from an earlier day is closed at the next
   session's first cycle.

Replayed on the last cached session through the real engine on a Rs 20,000 account: 6 of 7 signals entered (1 to 29
shares each), 1 skipped with its reason, flat at the close.

**What this does not change.** The rule still has no edge. Phase 0 makes the paper account measure honestly; results before
2026-09-28 belong to orb-v1 and should not be pooled with orb-v2.

### Intraday Phase 1: one simulation path, and history that grows (2026-09-28)
- **The backtest is the live engine.** `src/research/intraday_replay.py` runs `IntradayEngine.step()` every five minutes of every
  stored session against a real `PaperBroker`, so sizing, skips, stops, targets, the daily-loss halt, the square-off, fees and
  slippage are the live code paths (the old backtest had its own simulator and ignored account size). Assumptions a replay
  cannot avoid: the bar in progress shows only its open at each cycle; fills at that open plus 0.05%; stops/targets fill at their
  level; volume is final. **Result on all 58 archived sessions, Rs 20,000, live settings: -14.3%** (380 trades, win rate 34%,
  32 targets / 106 stops / 242 squared off, 121 signals skipped (in the last 8 sessions every skip was a share dearer than the
  position cap), Sharpe -8.5, max drawdown -14.3%,
  28% profitable days, -1,463 first half / -1,399 second half). It agrees with the per-trade audit (about -0.25% a trade).
- **The rule is written once.** `first_breakout` (numpy) is used by the live engine and every research script; a test pins it
  to a plain bar-by-bar loop on random sessions and to every boundary of the rule. Vectorising it, with a leaner replay feed, made a replayed session about 3x faster (12 s to 4 s).
- **History beyond Yahoo's 59 sessions.** The engine now saves each finished session's 5-minute bars (`intraday_bars`, one
  session a day, `INTRADAY_ARCHIVE`); `scripts/intraday_archive.py` shows, backfills and imports. Nothing was invented: it only
  starts growing from now, so the tests below get stronger with time (about 125 sessions in six months).

### Intraday Phase 2: do any other ideas work? (2026-09-28)
Pre-declared in `src/research/intraday_hypotheses.py` before any result was seen, run by `scripts/research_intraday.py`: five
fixed rules plus the live rule as a control, each against a random-timing or random-side null; a candidate needs >= 300 trades,
net t >= 2.6 (per-date clustered), both halves positive, still positive at double slippage, and to beat its null (t >= 2.6).

| idea | trades | gross | net | net t |
|---|---|---|---|---|
| control: the live ORB long | 2,622 | -0.048% | -0.254% | -7.4 |
| H1 ORB short | 2,807 | -0.005% | -0.211% | -6.2 |
| H2 gap-and-go | 92 | +0.069% | -0.137% | -1.7 |
| H3 gap fade | 157 | +0.054% | -0.152% | -1.6 |
| H4 first-hour momentum | 945 | +0.032% | -0.174% | -4.4 |
| H5 last-half-hour momentum | 2,070 | +0.003% | -0.203% | -13.6 |

**No candidates: none of these ideas beats the live rule.** Every idea earns about nothing before
costs (best +0.07%) and costs are ~0.2% a round trip. The harness is not blind: a test plants a 1.2% late-day continuation and it
is flagged as a candidate, and the same market without it is not. Limits, stated plainly: 58 sessions is one market regime; with
that many dates an edge smaller than ~0.35% net per trade would not be detectable (though any edge that small could not pay
0.2% of costs either); H2 and H3 had too few trades (92, 157) to judge. Re-run `scripts/research_intraday.py` as the archive
grows, and test new ideas the same way.

## Live-data review and fixes (2026-10-01)
A read of the production database (825 decisions on 50 stock-sessions, 2026-09-25..30) found three defects in how the AI's
calls reach orders. None was visible in tests; all are fixed.
- **Stale bars.** Yahoo posts NSE daily bars hours after the close. The snapshot took whatever bar existed at the first
  fetch and cached it for the whole session, so 269 of 825 decisions (33%) were made on a bar two sessions old and then
  filled at today's price. A snapshot whose bar is older than the last completed session is now refused
  (`BarNotReadyError`), never cached, and the stock shows as WAIT until the bar is published.
- **The same bar answered twice, differently.** 22 of 50 stock-sessions flipped between BUY and HOLD. The prompt cache
  worked (identical inputs got identical answers); the flips came from process restarts, after which re-downloaded data
  differing in the 12th decimal missed the cache and the model, sampled at its default temperature, answered again
  (e.g. HOLD 0.65, then BUY 0.70). With confidence near the 0.60 gate, that is buying on a re-roll. Now each stock is
  decided once per completed bar: later cycles and restarts reuse the recorded answer (`remembered_signals`, a LangGraph
  conditional edge from fetch_data straight to collect), a fail-safe HOLD is never reused, and requests are sent at
  temperature 0 (`LLM_TEMPERATURE`).
- **Corporate actions.** The paper broker ignored splits, bonuses and dividends: a 1:1 bonus halves the split-adjusted
  price and would fire the 15% stop as a fake loss. Positions are now adjusted on the ex-date (quantity times the ratio,
  stop and target divided by it, cost basis kept) and dividends credited; the ledger reconciliation includes them.

## Can the decision memory be seeded from history? Pre-declared walk-forward test (2026-10-01): FAILED
The memory needs 30 matured observations per setup label and 60 sessions to mature, so it would stay silent until about
January 2027. `scripts/seed_setup_memory.py` rebuilt the setups it would have learned from: on the first session of every
week, the live scanner's top 15 on all NSE stocks (today's list: survivorship bias), the snapshot the agent would have
seen, and the 60-session net outcome; 6,654 setups, 2017-12..2026-06. The walk-forward then asked the real `SetupMemory`
about every setup from 2022-06 on, using only outcomes finished by that day. Gate, fixed before running: setups it rated
above the market-wide baseline must beat those it rated at or below it, with the 95% interval above zero and positive in
both halves.

| Memory's rating | Setups | Mean net 60-session return | Win rate |
|---|---|---|---|
| above baseline | 1,538 | +6.48% (±1.31%) | 55% |
| at or below baseline | 1,590 | +7.69% (±1.34%) | 55% |

Above minus below: -1.21% (95% interval -3.08% to +0.67%); first half -0.40%, second half +0.50%. **Failed**: the
memory's labels (trend shape, RSI decade, ADX and volume bands) do not separate winners from losers among the scanner's
picks. `LEARNING_SEED` stays off. This also says the live memory (`LLM_LEARNING`) is unlikely to add value once it starts
speaking; that phase is left as it is (it is silent until then) and is a candidate to switch off, the owner's call.

## Earnings-date veto: not built, no usable free data (2026-10-07)
Idea: don't buy in the days before a quarterly results announcement (a gap the price data cannot see). Checked first:
Yahoo's past results dates are missing or stop years ago for the stocks this bot trades (none for UNIPARTS or CUPID,
STLTECH ends 2021, TFCILTD 2020; only large caps such as RELIANCE are covered), so it cannot be tested on history; and
Yahoo knew the upcoming results date for 1 of the 14 stocks the bot held or ranked that day. A veto blind to 13 of 14
stocks would look like protection without being any. NSE publishes the calendar, but its terms forbid automated
collection; a results file downloaded by hand each week would be the compliant route if it is ever wanted.

## Late daily bars completed from 5-minute data (2026-10-07)
After the stale-bar fix, 8-11 stocks a day (including held positions, whose trend exit then ran ~5 hours late) waited
until Yahoo posted the previous day's daily bar at about 14:20 IST. The previous session is now built from the 5-minute
bars the bot already downloads (open first, high max, low min, close last, volume summed), only when they cover the
session to at least 15:10. Checked against Yahoo's official daily bars on 2026-10-05/06: close identical or within
0.2%, highs/lows within ~0.1%, volume ~97%.

## Bigger positions (10 x 8%) vs the live 10 x 5%: pre-declared test FAILED (2026-10-07)
Rs 20,000, 15% stop, trend exit, costs, 3.5% cash sweep. Gate fixed before running: 8% must beat 5% on return in all four
cases, with Sharpe never lower by more than 0.05 and max drawdown better than -40%.

| Case | 10 x 5% (live) | 10 x 8% |
|---|---|---|
| All NSE, full 2017-2026 | +195%, Sharpe 1.13, DD -27% | +359%, Sharpe 1.06, DD -39% |
| All NSE, last 3y | +48%, Sharpe 1.09, DD -19% | +80%, Sharpe 1.11, DD -29% |
| Nifty 500, full | +184%, Sharpe 1.12, DD -24% | +487%, Sharpe 1.23, DD -36% |
| Nifty 500, last 3y | +74%, Sharpe 1.57, DD -13% | +68%, Sharpe 1.02, DD -26% |

Larger positions mostly buy more return with more risk, not better trading: Sharpe falls in two cases, and over the
most recent Nifty 500 window 8% loses on return and risk. Sizing stays 10 x 5%.

**Owner's decision 2026-10-10: live sizing changed to 10 x 8%** (`MIN_POSITION_PCT=MAX_POSITION_PCT=0.08` in `.env`),
so that about Rs 15,000-16,000 of the Rs 20,000 is working (the 80% exposure cap still applies) instead of ~43%. This is a
chosen trade of more risk for more return, not a better strategy: the table above is the expectation (drawdowns of
-26% to -39% instead of -13% to -27%, so the 20% drawdown pause will trigger more often). Positions opened at 5% keep
their size, and **held positions are never topped up**: at the time the risk engine approved the extra shares and the paper broker refused a second buy of a held stock ("position already open"), so the order was logged as SKIPPED_OPEN_ORDER (since 2026-10-16 the risk engine itself rejects it: "already held: no top-ups"). Only slots freed by an exit are refilled at 8%, so the invested share rises only as old positions leave. (An earlier version of this note said held stocks would be topped up: that was wrong. It was found independently on 2026-10-13 and again on 2026-10-15, when the account was still 44% invested after four sessions.)

## The AI's job, redesigned (2026-10-09): from second-guessing the chart to reading what the chart cannot show
**Finding (live data, 134 stock-sessions, 2026-09-25..10-08).** The rule said BUY on 116; the AI bought 39. The stocks it
rejected and the ones it bought were indistinguishable on everything it was shown (median RSI 56.4 vs 57.2, Bollinger
position 0.59 vs 0.60, 6-month momentum +120% vs +121%, volume trend -19% vs -16%), and so were the results (5-session
net +3.07% for the rule's picks it passed, +3.12% for those it bought). Its usual reasons ("weak volume", "extended")
applied equally to both. Every backtest assumed the AI approves the rule's picks; live it was a coin flip that pushed the
account down the momentum ranking. Root cause: it re-judged the same price data with no information the rule lacked, was
never told why a stock was picked, and was framed as "cautious".

**Market-regime protection, pre-declared test: FAILED.** Live account, no new buys while the Nifty 50 closes below its
200-day average. Gate: drawdown at least 3 points better and Sharpe no lower, in all four cases.

| Case | Baseline | Regime gate |
|---|---|---|
| All NSE, full | +194.6%, Sharpe 1.13, DD -27.4% | +93.1%, Sharpe 0.77, DD -25.6% |
| All NSE, last 3y | +48.4%, Sharpe 1.09, DD -18.9% | +33.3%, Sharpe 0.89, DD -15.2% |
| Nifty 500, full | +183.8%, Sharpe 1.12, DD -23.5% | +194.8%, Sharpe 1.25, DD -20.5% |
| Nifty 500, last 3y | +73.9%, Sharpe 1.57, DD -12.8% | +63.0%, Sharpe 1.61, DD -8.4% |

On all NSE stocks it halved the full-period return; weak markets are where many later winners are bought. Not adopted as a
rule, and the AI is told a weak market alone is not a reason to skip a buy.

**What changed.** One informed analysis per stock (`PROMPT_VERSION` technical-v10, `FEATURE_VERSION` indicators-v4): the
chart and the rule's verdict, the stock's 12-1 momentum (why it was picked), the company's last quarters and ratios from
Yahoo (sales, profit, year-on-year growth, debt/equity, margin, promoter holding; checked to cover every stock the bot
held or ranked), and the market situation. It follows the rule unless the company data gives a concrete, numbered reason;
its company and market checks are recorded with the data they used, so replay rebuilds the exact prompt. The veto-only
critic stays. Removed, with their settings: the decision memory (failed its walk-forward test, 2026-10-01) and its
seeding tool, the separate market-context call (now part of the one analysis), the phase-ablation and walk-forward
harnesses and the historical AI backtest (`scripts/backtest_ai_agent.py`): an AI cannot be fairly replayed on past dates
(the model has seen what happened, and Yahoo's company data is today's, not what was known then). The AI is therefore
judged forward only: the weekly Telegram report compares the rule's picks the AI bought with those it passed.

## Quality + momentum: pre-declared test FAILED (2026-10-10)
Idea: buy only momentum stocks with healthy company results. No affordable, permitted source has 10 years of Indian
quarterly results (EODHD has no NSE/BSE at all; NSE's own data may not be collected automatically), so the test used
Yahoo's yearly results (March 2023-March 2026) over 2023-06-01..2026-09-25.
- Known-at-the-time rule: a year's results count only 62 days after the year ends (SEBI's 60-day deadline).
- Quality: profit > 0, return on equity > 12%, debt/equity < 1. Applied to new buys only; ranking unchanged.
- Live account: Rs 20,000, 10 x 8%, 15% stop, trend exit, costs, 3.5% cash sweep.
- Gate (fixed before running): higher return AND higher Sharpe AND max drawdown no more than 1 point worse, on both
  universes.

| Universe | Momentum (live) | Quality + momentum |
|---|---|---|
| All NSE | +120.2%, Sharpe 1.35, DD -35.8%, 93 trades | +118.2%, Sharpe 1.34, DD -25.9%, 88 trades |
| Nifty 500 | +134.9%, Sharpe 1.46, DD -28.9%, 81 trades | +114.2%, Sharpe 1.41, DD -26.0%, 91 trades |

About half of all candidate-days passed the quality rule. It lowered the worst fall (by 10 points on all NSE) but did
not raise return or Sharpe in either universe. **Not adopted.** The drawdown effect is noted, not acted on: it was not
the pre-declared goal, and 3 years with today's listed stocks only is a short, survivorship-biased sample.

## Intraday on 2 years of data: no rule beats its costs (2026-10-10)
A community dataset of 1-minute bars (214 F&O stocks, 2024-04-01..2026-04-30, 516 sessions; no licence file, kept local
and uncommitted in `research_cache/`) was checked against Yahoo: every regular session complete (375 bars), daily volume
99% of Yahoo's, closes within a median 0.14% (NSE's official close is a 30-minute average). Converted to 5-minute bars:
109,059 stock-sessions, 19x the archive. Same pre-declared criteria as Phase 2; detectable edge about 0.15-0.21% a trade.

| idea | trades | gross | net | net t | vs null t |
|---|---|---|---|---|---|
| control: the live ORB long | 37,390 | +0.028% | -0.178% | -13.2 | -1.5 |
| H1 ORB short | 38,167 | +0.021% | -0.185% | -13.3 | -4.1 |
| H2 gap-and-go | 2,648 | +0.157% | -0.049% | -2.2 | -0.1 |
| H3 gap fade | 6,111 | -0.002% | -0.208% | -1.2 | 3.2 |
| H4 first-hour momentum | 34,332 | +0.056% | -0.150% | -6.8 | 2.4 |
| H5 last-half-hour momentum | 54,397 | +0.029% | -0.177% | -26.3 | 3.3 |
| H6 ORB in 12-1 momentum leaders (new) | 6,713 | +0.078% | -0.128% | -8.7 | -0.7 |
| H7 ORB held to the close (new) | 37,390 | +0.033% | -0.173% | -12.8 | -1.5 |
| H8 one trade a day, strongest volume (new) | 513 | -0.027% | -0.233% | -4.2 | -4.1 |

H6-H8 were declared before they were run. **No candidates.** The 3-month result holds over 2 years and both halves: the
live rule's breakout is no better than a random entry time (null t -1.5), and every idea's gross edge (best: gap-and-go
+0.16%) is smaller than the ~0.21% a round trip costs (fees + 0.05% slippage a side). H6's better gross comes from the
leaders drifting up, not from the breakout (it does not beat its own null). The intraday engine keeps running and
recording; what would have to change is the cost per trade or a gross edge above it.

### Machine-learning filter for the intraday ORB rule: pre-declared test FAILED (2026-10-10)
Every live ORB long signal in the 2-year dataset (37,390) labelled with its net return under the live exits; 16 features
known at the entry bar (range width, volume ratio, entry time, gap, breadth, breakout strength, stop distance, VWAP
distance, day and market move so far, the stock's 1-day/5-day return, 12-1 momentum, 20-day volatility, Nifty vs its
200-day average, weekday). One fixed model (sklearn HistGradientBoostingRegressor, never tuned on the test year), trained
on 2024-04..2025-03, April 2025 left out, judged once on 2025-05..2026-04 (18,738 candidates). Rule: take a trade only when
the predicted net return is > 0.

Result: 2,164 trades selected, net -0.211% (all candidates -0.180%), both halves negative, paired t vs taking everything
0.3. The predictions carry no information out of sample: rank correlation with the actual result -0.02, and the decile the
model liked best (+0.13% predicted) made -0.20%. What it learned from the first year did not repeat in the second. **Not
adopted.** The features that describe a breakout do not separate good breakouts from bad ones here, which matches the
audit and the hypothesis tests.

### Searching for a better intraday signal: explore on year 1, confirm on year 2 (2026-10-10)
Pre-declared: 19 variants from five families with a stated reason (gap-and-go by gap size, leaders-only and exit; short-term
reversal; cross-sectional intraday momentum; market intraday momentum; momentum-leader drift), explored freely on
2024-04..2025-03; a fixed rule picked the one with the best date-clustered t among those with >= 300 trades and a positive
net; that one alone was run once on 2025-05..2026-04 with the Phase 2 criteria.

Year 1: reversal, cross-sectional momentum, market momentum and leader drift all lost more than the live rule (net -0.19% to
-0.35%). Only gap-and-go was positive after costs, and more so for bigger gaps (gap >= 1%: -0.08%, >= 2%: +0.03%, >= 3%:
+0.16%; leaders-only higher still but on 40-114 trades). Selected: **gap up >= 2%, first close above the opening range
in the first hour, stop at the range low, held to 15:15**.

Year 2 (once): 345 trades, gross +0.297%, **net +0.091%**, both halves positive (+0.06% / +0.11%), but date-clustered t
-0.2, -0.009% at doubled slippage, and no better than a random entry time on the same stocks (paired t -0.7). **Fails.**
It is the first idea to stay positive after costs in both years, but on 79 trading days an edge below ~0.55% a trade cannot
be told apart from luck, and the null test says the gain comes from big-gap stocks drifting up that day, not from the
breakout timing. A lead to watch forward, not a rule.

### Gap-and-go added as a second intraday PAPER strategy (2026-10-10, gapgo-v1)
On the owner's decision, the near miss above runs forward in paper, never with real money: gap up >= 2% over the previous
session's close, then the first 5-minute close above the opening range high between 09:30 and 10:30; stop at the range
low, no target, squared off at 15:15. Its own Rs 20,000 paper account (`GAPGO_DATABASE_URL`, `gapgo.db`), the same
universe and INTRADAY_* sizing as the breakout engine, stepped in the same process; Telegram `/gapgo`, `/gapgo_history`;
every signal recorded with system version `gapgo-v1`. The rule is one function (`strategy.first_gap_breakout`) used by
the live engine and the research test (re-run through it: identical trades and results). The breakout engine is unchanged.
Judge it on its own forward record: the 2-year test had ~1.4 signals a day across 214 stocks, so on the ~100-stock live
universe expect roughly one every one or two days; months are needed before the record means anything.

### Gap-only control vs gap-and-go: timing or selection? (2026-10-10)
Pre-declared control: the same gap filter (>= 2%), entry at the 09:30 close with no breakout needed, the same stop (range
low), held to the square-off. 2 years, 214 stocks:

| rule | trades | gross | net | net t | 2x slippage |
|---|---|---|---|---|---|
| gap-and-go (breakout by 10:30) | 750 | +0.294% | +0.087% | +0.6 | -0.013% |
| gap-only (enter 09:30) | 2,806 | +0.099% | -0.107% | -2.0 | -0.207% |

Per trade, the breakout condition looks like it matters: gap stocks that never broke out lost -0.53% a trade under
gap-only. But compared date by date on the 211 dates both traded, gap-only did better (-0.22% a day for gap-and-go,
paired t -2.0): on days with breakouts, buying every gap at 09:30 caught the same winners earlier and cheaper. So the
gap-and-go edge seems to come mostly from staying out on days when gaps fail, not from better entries on the days it
trades. The earlier sentence "the gain comes from big-gap stocks drifting up" was too simple: the evidence is mixed and
not conclusive either way, which is why the control is worth measuring forward.

### The live engine replayed on 2 years, Rs 20,000 account (2026-10-10)
`scripts/backtest_intraday.py --bars-file research_cache/intraday_5m_2y.pkl` (live engine + paper broker, INTRADAY_*
sizing, intraday fees, 0.05% slippage a side, 2% daily-loss halt, 5 positions):

| strategy | trades | win rate | fees | Rs 20,000 -> | max drawdown | 1st / 2nd half P&L |
|---|---|---|---|---|---|---|
| ORB (live rule) | 3,330 | 38% | Rs 6,743 | Rs 6,111 (-69%) | -71% | -9,454 / -4,436 |
| gap-and-go | 337 | 46% | Rs 1,076 | Rs 20,170 (+0.9%) | -8.4% | +367 / -197 |

Execution assumptions checked trade by trade on 3 months (432 ORB trades): never more than 5 positions open; no position
above 20% of equity or risking more than 0.5%; every entry exactly the next bar's open + 0.05% and every square-off the
15:15 open - 0.05%; fees equal the intraday schedule on all trades (0.106% of value on Rs ~3,200 positions); no trade
before a stock's first bar; 97 signals skipped because one share cost more than the 20% cap. The replay's per-trade loss
(-0.23%) is a little worse than the research estimate (-0.18%) because the live engine enters at the NEXT bar's open,
not the signal bar's close. Remaining bias: the 214 stocks are today's F&O list (survivorship), wider than the live
top-100 universe. At account level gap-and-go is about break-even (positive first year, negative second): the +0.09% a
trade of the research does not survive next-bar entries on a Rs 20,000 account. The forward paper comparison with
gap-only (below) is how it will be judged.

### Gap-only control added (2026-10-10, gaponly-v1)
Owner's decision, paper only: its own account (`GAPONLY_DATABASE_URL`, `gaponly.db`, Telegram `/gaponly`). Frozen rules
in `src/intraday/strategy.py`: a gap >= 2% bought on the close of the 09:25-09:30 bar on the 09:30 cycle only (never
chased later), stop at the opening-range low, no target, squared off at 15:15; skipped when the previous close is
unknown, the opening range is not the real 09:15-09:30 bars, or the entry is not above the stop. Same universe, sizing
and fee model as gap-and-go. Both gap accounts record the signals a full position limit made them skip. The breakout
engine and the swing bot are unchanged. Judged by `scripts/compare_gap.py`: gap-and-go is credited with a timing edge
only if it beats gap-only per trade AND date by date (paired t >= 2.6); the report also shows the same stock on the same
day, fees, daily return, drawdown and how much of each account was used.

## Broker research calls (2026-10-15, swing-v2 / orb-v3; NOT backtested)
The owner's broker publishes research calls (Swing Trade, Momentum, Stellar Pick, BTST, Intraday, F&O) on its client portal.
The bot reads them as an extra input; it does not copy them. No call has been shown to have an edge: on the day they were
inspected, 3 of 22 closed equity calls hit their target and 19 hit their stop-loss, so the AI is told they are an
unproven second opinion.
- **Access** (`src/portfolio/`, `src/data/house_calls.py`): read-only, from the owner's own login. `/research_start` on Telegram
  starts one login (the portal's OTP is typed by the owner into Telegram and deleted at once; the bot never has the MPIN or OTP
  itself), reads the Research page every 10 minutes until 15:35 IST, and logs out. A network guard aborts any request that
  looks like a transaction. If the portal shows its login page the watch stops and is never retried automatically. Only
  data the page itself loads is used; no undocumented endpoint, scraping tool or stored session. Without a fresh read
  (older than 30 minutes) the bots ignore the calls and trade exactly as before.
- **Swing:** the stocks of open Swing Trade, Momentum and Stellar Pick buy calls are added to the candidates (they skip the
  screener's filters; what the screener and the mechanical rule would have said is recorded, not acted on). The AI is shown the
  call's numbers; it may raise or lower confidence but the call alone is not a reason to buy. A "HOUSE WARNING" goes to
  Telegram when a held stock gets an open SELL call or its call hits its stop-loss.
- **Intraday:** ORB adds the day's open Intraday buy calls to its scan (they still need a real breakout) and does not buy a
  stock with an open SELL call. The gap engines ignore the calls, to keep their comparison clean.
- **Recorded for later study:** every decision stores its `candidate_source` and the call shown (`house_call_json`), every
  ORB signal its `house_call`, and each read is added to a history table (`house_call_events`), so results can be split by
  source after a few weeks.
- **First live reads (2026-10-16):** the first read found no calls; the cause was a response shape the parser did not expect
  and data arriving after the page went quiet. It now waits 5 seconds longer and logs what it received and why any row was
  skipped.

## Paper budget raised from Rs 20,000 to Rs 25,000 (2026-10-16, at the owner's request)
Not a strategy change: the four paper accounts (swing, ORB, gap-and-go, gap-only) each received Rs 5,000 of cash and
their starting balance became Rs 25,000, so returns still measure against what was put in. The server's `.env` now has
`PAPER_INITIAL_CASH=25000`, `MIN_POSITION_PCT=MAX_POSITION_PCT=0.088` (was 0.08) and `MAX_PORTFOLIO_EXPOSURE_PCT=0.90`
(was the 0.80 default), so 10 positions can hold up to about Rs 22,000 (88%). `MAX_OPEN_POSITIONS` was raised from 10 to 15
later the same day, because ten ~Rs 1,000 positions left the account about 40% invested while the slots were full. The stop
and the intraday limits (0.5% risk, 20% cap, 5 positions) are unchanged; intraday sizing is by stop distance, so it scales
with equity without a setting. Results before this date were measured on Rs 20,000 and are not directly comparable.

## Swing paper account raised from Rs 25,000 to Rs 50,000 (2026-12-09, at the owner's request)
Not a strategy change: the swing account (`trading.db`) received Rs 25,000 of cash, added to `cash` and to `initial_cash`
together so the ledger still ties and the return still measures against what was put in (the account was flat, equity
Rs 24,996 on Rs 25,000, so the return stayed at about 0%). Today's start-of-day equity and last mark moved by the same
amount, so the day shows no gain and the daily-loss rule is not confused. A backup of the database before the change is
`backups/trading-before-50k-2026-12-09.db`. The two additions (Rs 5,000 on 2026-10-16, Rs 25,000 today) are recorded in the
new `capital_additions` table, which `scripts/forward_test_report.py` reads to set the account against the Nifty 50 on the
money actually in on each date (the equity history shows each as one jump, so measure swing from its trades, not from
that curve). `PAPER_INITIAL_CASH` stays 25000 in `.env`: it only seeds a new account, and the intraday accounts share it.
No sizing setting changed: 8.8% of the larger equity is about Rs 4,400 a position (was Rs 2,200), at most 90% invested,
so about 10 full-size positions. The 14 positions held today keep their smaller size, so the extra cash is deployed as
they exit and new buys are sized at the new equity. `scripts/shadow_report.py` now costs the record-only tests on Rs 4,400
(`LIVE_POSITION`), where the delivery fees weigh less than on Rs 2,200 (the depository charge is flat). The research
results above were run at Rs 25,000 and are not re-run; the minimum-ticket test (V6b) already covered Rs 50,000. The
independent holdout reserve seeds from `initial_cash`, so it now replays the approved decisions on Rs 50,000 from the
first day: its percentages stay comparable, its rupee figures do not match the account's before today.

**Position limit raised 15 to 20 the same day.** The account bought CPPLUS at 14:32 (1 share, Rs 4,551), which filled the 15th slot,
and every later BUY (24 stocks at the 15:02 cycle) was refused with "max open positions reached (15)" while Rs 22,956 of cash
sat idle: 14 of the 15 positions are the old Rs 700 to 2,400 ones. In steady state the limit does not bind at Rs 50,000: full-size
positions are about Rs 4,400 and the 90% exposure cap allows about 10 of them, as the cap did at Rs 25,000. So 20 slots only
lets the account fill the 90% cap while the small positions are still open; they leave by the trend exit and the stop as before.
Exposure, position size, stop and exit rules are unchanged. Not backtested separately: the earlier sizing test (15 x 8.8%
against 8 x 11% to 4 x 22%) varied slots and size together, and the exposure cap decides here.

**Core sleeve top-up bug (fixed the same day).** The 25% ETF sleeve buys toward its target share, but the paper broker refuses a
second buy of a held stock, so every top-up of NIFTYBEES failed with "position already open" (14:32 and 15:02 cycles). It could
not happen before: at Rs 25,000 the missing amount was under the sleeve's Rs 1,500 minimum buy. `PaperBroker.add_to_position`
now adds to a held ETF at a blended average price (buy fees are proportional, so the ledger still ties; stocks are still never
topped up). At Rs 50,000 the sleeve buys about Rs 3,200 of NIFTYBEES and Rs 5,100 of MID150BEES toward Rs 5,000 and Rs 7,500.

### Sizing at Rs 50,000 (2026-12-09; `scripts/research_swing_sizing50k.py`, rules and gate declared in the script first)
The stock part alone (Rs 32,500: 90% invested less the 25% sleeve), live configuration on Angel One daily bars of all NSE
stocks, only the number of stocks and each one's share changing. Sharpe / worst drawdown:

| Stocks x share | Full 2017-2026 | Last 5 years | Last 3 years | Avg position (full) | Fees (full) |
|---|---|---|---|---|---|
| 4 x 24.2% | 0.72 / -62% | 1.11 / -64% | 1.31 / -43% | 13,744 | 1.13% |
| 5 x 19.4% | 0.79 / -50% | 0.92 / -49% | 1.58 / -46% | 12,524 | 1.15% |
| 6 x 16.2% | 1.01 / -46% | 1.25 / -41% | 1.20 / -39% | 11,656 | 1.18% |
| **7 x 13.5% (live)** | **0.86 / -51%** | **1.09 / -41%** | **1.13 / -37%** | 7,658 | 1.27% |
| 8 x 12.1% | 0.78 / -46% | 1.18 / -40% | 1.20 / -34% | 5,511 | 1.39% |
| 10 x 9.7% | 0.92 / -45% | 1.28 / -33% | 1.19 / -35% | 5,260 | 1.42% |
| 12 x 8.1% | 0.58 / -55% | 0.96 / -34% | 0.85 / -43% | 2,672 | 1.84% |
| 15 x 6.5% | 0.75 / -49% | 1.10 / -38% | 1.02 / -37% | 2,820 | 1.80% |

**No variant passed; the live sizing stays.** 10 x 9.7% was the only one to beat the base in all three windows (Sharpe +0.06,
+0.19, +0.06, shallower drawdowns), but both its neighbours fell below the base over the full period, the sign of a lucky draw
rather than a real optimum. Results zigzag from one size to the next, so no size is reliably best. What is consistent: 12 and
15 small positions are worst, paying 1.7-1.9% in fees against 1.1-1.3% for 4-7 bigger ones (the flat depository charge), which is
what the live account paid on its Rs 1,278 average (1.82%). So the account should hold about 7 stocks of about Rs 4,400 and not
more, smaller ones. `MAX_OPEN_POSITIONS=20` only lets the old small positions coexist with new full-size ones until they leave;
the 90% cap holds the account to about 7 stocks plus the sleeve.

### The real account: Rs 20,000 copying the Rs 50,000 paper account (2026-12-09, at the owner's request; off until REAL_TRADING=on)
The real Angel One account will copy the swing paper account at a fixed ratio, REAL_BUDGET / the paper capital = 20,000 /
50,000 = 0.4: real shares are paper shares x 0.4 to the nearest share, so each real position is the same share of Rs 20,000 as
the paper one is of Rs 50,000 and the two accounts move in step in percent. The index ETFs are copied too (about Rs 2,000
NIFTYBEES and Rs 3,000 MID150BEES at their targets). The money in real positions never exceeds Rs 20,000 at cost, whatever else
the Angel One account holds. A deposit into the paper account lowers the ratio, and the real account is trimmed to it.
What 0.4 costs: a real stock position is about Rs 1,760 (8.8% of Rs 20,000), where a delivery round trip costs 2.27% in fees
(the flat Rs 23.60 depository charge per sale) against 1.47% on the paper's Rs 4,400; the sizing test above found
positions this small consistently worst. And a stock whose price is over about Rs 2,900 (one paper share) rounds to no real
share and is skipped (told on Telegram), so the real account will miss some of the paper account's trades and drift from it.

## Market pulse: join the sectors that are surging today (2026-10-16, swing-v3, technical-v12; NOT backtested)
Prompted by the IT stocks rallying 8-15% in a month while the screener could not see them: the long-term filter wants price
above a rising 50- and 200-day average and ranks by 12-1 month momentum, so a sector that turns up after a year-long slump
never qualifies. Earlier tests (above) found sector/breadth *gates* did not help; this is different (it adds candidates from
what the market is doing today, instead of filtering the existing ones) and, by the owner's decision, it is judged on live
results rather than on history: there is no backtest behind it, so treat it as an experiment, small by construction.
- **Detection** (`src/data/market_pulse.py`), from the daily bars the scanner already downloads: a *mover* is liquid, above its
  50-day average, up 8-35% over 21 sessions (a month past +35% is a blow-off), RSI(14) below 80. A *hot group* is a Yahoo
  industry (sector if none) with at least 3 movers among the 150 strongest. Broad Yahoo sectors were tried first and rejected
  after a dry run: in a wide small-cap rally every broad sector looks hot.
- **Action:** up to 5 hot-group stocks per cycle (most liquid first, affordable, not held) join the candidates with
  `candidate_source = "pulse"`; at most 3 pulse positions are open at once. The AI sees a MARKET PULSE line and a baseline
  that says BUY while price is above MA50 with RSI below 80; the risk engine, the 8.8% size, the 90% exposure cap, the
  position limit and the 15% stop are unchanged. Stocks outside a hot group get byte-for-byte the v11 prompt (tested).
- **Exit:** a position whose buy came from the pulse is sold on a close below its 50-day average (its 200-day line is not yet
  reclaimed, so the usual exit would sell it the next day); every other position keeps the 200-day exit.
- **Switch:** `MARKET_PULSE=false` returns to the screener only. Every decision records `pulse_json` and `candidate_source`, so
  pulse trades can be compared with the rest after a few weeks.
- **Dry run on 2026-10-16 (server, read-only):** 102 movers; hot groups included Information Technology Services (8 stocks,
  average +13%), Steel, Aerospace & Defense, Specialty Chemicals; first picks HCLTECH, COFORGE, WHIRLPOOL, TARIL, RSYSTEMS.
- **Known limits:** it reads completed daily bars, so it reacts a session late; Yahoo's labels are coarse for some stocks; the
  intraday engines are not changed.
- **First live cycle (2026-10-16):** HCLTECH was bought (one share); COFORGE and WHIRLPOOL were approved by the AI but blocked
  because the account was already at its position limit (pulse stocks share the swing slots; none are reserved for them).

## Paper-trading reliability (2026-10-16; no change to what any strategy trades; implemented, awaiting deploy)
- **Alerts (intraday engines, once per fault, again if it clears and returns):** a failed square-off; a stop/target that could
  not be checked (price feed failed); a position valued at cost (no price); a scan returning bars for under 80% of the stocks
  asked for, or a download that raised; a fill priced from a bar that started over 10 minutes earlier; gap-only's 09:30 step
  starting after 09:33. Each evening every intraday account sends one line: universe, stocks with bars, signals by outcome and
  reason, entries, exits, net P&L. Fault-injection tests cover each alert; a normal day raises none.
- **Views write nothing:** `/intraday`, `/gapgo` and `/gaponly` use `PaperBroker.valuation()`, which settles no stop, applies no
  corporate action, credits no interest and writes no row. Before, a command sent to the swing process could settle another
  process's account.
- **Step order:** gap-only, then gap-and-go, then the breakout engine, with each step's start time logged, so the one step
  gap-only trades on does not wait behind the others (the first engine also pays for the shared download).
- **No top-ups:** the risk engine rejects a BUY on a stock already held ("already held: no top-ups"), as the broker already did,
  so the swing logs no longer show approved BUYs that end as SKIPPED_OPEN_ORDER.
- **Wiring:** the intraday daily-loss limit is a setting (`INTRADAY_MAX_DAILY_LOSS_PCT`, default 0.02, unchanged), also used by
  the replay; positions open at start-up are remembered before anything is settled, so a stop hit while the process was down is
  still reported.

## Intraday improvement tests, and what was learned (2026-10-19)
Run once each, with the rules and the pass criteria declared first, on the 5-minute archive: 492 stocks (the frozen top 500 by traded
value), 58 sessions (2026-07-27 .. 2026-10-19). A pass needs 300 trades, date-clustered t >= 2.6, both halves positive, positive at
twice the slippage, and a better result than the comparison rule day by day. **None passed.** The round trip costs about 0.21%.
- **Live ORB:** 10,948 signals, gross -0.002%, net -0.21% a trade. Costs against no gross edge. No segment (entry time, range width,
  stop distance, volume surge, price, gap, liquidity, breadth) beats costs in both halves; the best gross figures are about +0.08%.
- **Stocks in play (I1):** the 10 highest relative opening volumes a day, long above the 5- or 15-minute range: 95 and 78 trades,
  -0.12% and -0.20%. **Cost filter (I3b):** skipping setups whose round trip is over a quarter of the stop distance: -0.20% on 9,304
  trades (live -0.21%). **Ranking (R1):** the 5 ORB signals a day with the highest time-of-day relative volume: -0.22% (day's best, hindsight)
  and -0.24% (first five by time), against -0.30% for five random ones (t 0.3 to 0.6; 220 trades). All dropped from the code.
- **Gap-and-go** (2% gap, 5 slots): 168 trades, -0.12%. **Bigger gaps are worse**: >= 3% -0.49%, >= 4% -0.59%, >= 5% -0.87% (the
  12 trades >= 7% earned +0.81%). So "largest gap first" (I2a) is the wrong premise, and the cap drops only 23 of 191 signals, so it
  never changed a trade. **Skip weak-gap days (I2b)** earned +0.115% a day against -0.076% and **break-even stop after +1R (I2c)** -0.00%
  a day (t 1.2 and 1.3 over 58 dates): leads, not passes; both are still tested.
- **Day type:** the share of the universe opening above its previous close (DT1). Compared per date, ORB's passing days beat its
  skipped days by +0.14% (t 1.3) and gap-and-go's go the other way (t -0.3). A VIX rule showed nothing (t 0.6, -0.7) and was dropped.
  Do not read "vs null t" for a rule that skips days unless a skipped day counts as 0: any filter flatters a losing rule otherwise.
- **News:** broker results dates come from Yahoo, whose times are not reliable (46% fall inside trading hours, on exact half-hours), so
  the flag is by date only ("results on the previous or this session's date"). Gap-and-go: 19 flagged signals +0.51% against 75 at
  -0.46%; ORB 153 at -0.07% against -0.22%. Far too few to trade on; kept as a column to rerun as sessions accumulate.
- **Swing sizing** (Rs 25,000, real delivery fees, 10-year backtest on today's top 500, so survivorship-biased): 15 x 8.8% (live) was
  best over the full period (+23.5% a year) but 8 x 11% to 4 x 22% were better over the last 3 to 5 years. No variant beat live in all
  three windows, so sizing stays. The fixed demat charge is real (a Rs 1,500 position pays 1.38% round trip, Rs 5,000 pays 0.64%) but
  moved the live setup's yearly return by only about 0.4 points against the same limits on Rs 10 lakh.
- **Broker research calls:** the portal also sends rows typed "Book Profit" (a call whose profit the desk has booked). They are kept as
  ended calls (side read from the prices) and a held stock gets a warning; any other unseen type is skipped and logged with its value.

## The same tests on 8 years of Angel One history (2026-10-21)
*Removed 2026-10-21 after these results:* the Angel One download, `research_bars.db`, the results-date flag, the day-type
tests and the round-2/3 research code (I2b, I2c, DT1, R1-R5, T1-T2). The findings below stay as the record; the code is
in the working-tree history only, not in git.
`research_bars.db` (Angel One, 5-minute, 2018-01-01 .. 2026-10-19, 195 stocks) plus the live archive: 332,843 stock-sessions over
2,168 dates, about 12 times the 58 sessions above, covering the 2020 crash, the 2021 rally, 2022 and the sideways years. Same
pre-declared criteria. **No rule passes, and the round-1/2 results are now firm, not "too little data":**
- **Live ORB:** 116,908 trades, gross -0.02%, **net -0.23% a trade (t -27)**, negative in both halves and worse than a random entry
  time (t -4.5). About Rs 11 lost per Rs 5,000 trade. No filter tried (day type, track record of the stock) rescues it.
- **Live gap-and-go (5 slots):** 1,815 trades, gross +0.15%, **net -0.06%**: costs take a thin gross edge. The break-even stop (I2c,
  -0.05%), skipping weak-gap days (I2b, -0.12%) and the breadth filter (DT1, -0.01%) do not change that.
- **Round 3** (research code since removed; output in `logs/research_round3.log`): stocks-in-play ORB -0.16% (28,686 trades), big-gap fade -0.28%, leaders on a weak tape
  -0.26%, VWAP stretch reversion -0.20%, ORB on "proven" stocks only -0.21%. All fail.
- **The one lead: gap-and-go right after results (R4).** Only sessions after the stock reported results the previous session (so known
  before the open): **231 trades, net +0.35% a trade, positive in both halves (+0.16% / +0.54%) and still +0.25% at twice the
  slippage**, but t 1.5 and under 300 trades, so not a pass. Gap-and-go on the stock's own good record (T2) is +0.20% on 79 trades.
  Both point to the same thing: news-driven gaps continue, ordinary ones do not.
- **A look-ahead fixed before these runs:** the results flag had counted results dated on the trading day itself, which often come out
  after 15:30. It now counts only the previous session's date. The earlier "+0.33%, 262 trades" slice included that leak.

## News-catalyst intraday (News-Catalyst v1, started 2026-10-21)
**Why.** On 8 years of 5-minute history every price-pattern rule lost to the ~0.21% round-trip cost; the only setups whose gross
move beat it were sessions right after a company's results (above). This strategy trades only stocks with real news, read
from the exchange filing itself. Untested: it starts as a paper account and is judged by the gates below.

**Rules, fixed before any result (src/news/strategy.py, labels.py; NEWS_VERSION news-v2 from 2026-10-23, news-v1 before).**
- *Universe:* the 200 most liquid of the intraday universe, price >= Rs 100, >= Rs 50 crore traded a day (20-session average),
  refreshed daily. The 2%/5% price-band filter cannot be applied (free data has no bands); as an approximation no entry is
  taken 9% or more above the previous close.
- *News:* BSE's official "Latest Corporate Announcements" RSS feed, NSE's announcements feed only when BSE's fails, polled
  every 60 s from 08:30 to 15:00 and every 5 minutes otherwise (BSE's feed restarts each night, so evening results must be
  read the same evening). Headlines and links are stored; a filing's PDF is read once for the AI and never stored. No
  filing, no trade: news articles never trigger one (the Economic Times context feed of the plan is not wired in yet).
  Both exchanges refuse a client that names itself a bot, so the reader sends a browser's agent string.
- *AI (reads, never decides):* routine subjects (trading window, transcripts, record dates...) are dropped without a call.
  For the rest the AI returns event type, direction, surprise and the figures copied from the filing; the code computes the
  profit change. Material: results with profit >= 20% up or down on the SAME quarter a year earlier, direction agreeing,
  surprise large or moderate; an order >= 2% of market value; anything else only with a large surprise. Unreadable = unclear
  = ignored. Two prompt traps found on the first live filings (2026-10-21) and fixed before the start: the AI compared with
  the previous quarter instead of a year earlier (ADANIGREEN: read -24%, really +16%), and mixed consolidated and standalone
  figures (ETERNAL). The prompt now names the year-ago column and requires both figures from one table.
  *Model (2026-10-21):* the configured free models were tested on 11 real filings against answers checked by hand (results
  with the year-ago column first or second, consolidated against standalone, order wins, routine): nvidia/nemotron-3-ultra
  -550b got all 11 right in three runs out of three and leads `NEWS_MODELS`; dots-3-note (9-10/11, it prefers the
  standalone profit) and nemotron-3.5-lightning (9/11) follow as fallbacks. The test also showed the ratings, not the
  numbers, caused most wrong decisions (a +74% profit rated "no surprise"), so the prompt now defines direction and
  surprise by fixed measures (results: sign of the change; 40%+ large, 20-40% moderate). Not every company puts the
  previous quarter second (GALLANTT puts the year-ago quarter there), so the AI must read the column dates and give no
  figures when it cannot.
- *Entries (long only):* A, overnight news: gap 0% to +8% (v2, 2026-10-23; v1 needed +2%), first 5-minute close above the 09:15-09:30 high from 09:30 to
  10:30 while above VWAP, stop at the 09:15-09:30 low, skipped if that stop is over 3% or under 0.6% away. B, news filed
  09:15-14:30: the first bar closing after the filing closes >= 0.75% above the price at filing on >= 3x that time of day's
  normal volume (its average on the earlier sessions of the 5-day download); stop at the filing price. C: no longs when
  under 40% of the universe is above its previous close at 09:30. D (v2): skip when Angel One's live quote shows a spread over 0.5% or a seller-heavy order book (balance under -0.3). Negative news is logged, not traded.
  *v2 (2026-10-23, the user's call to trade on the price reaction, not only record it):* the +2% gap floor kept the account out of every filing in a falling market (28 material filings, 0 fired; WELCORP gapped +0.2% and faded 5%). The breakout over the opening range, VWAP and the breadth filter already require the price to confirm, so the floor is now 0%. The thresholds in D are not tested; filings carry the system version, so v1 and v2 results are kept apart in `news_report.py`.
- *Exits and risk:* stop to the entry after +1R, no target, out at 15:15. 0.5% of equity at risk per trade, <= 20% and
  >= Rs 3,000 per position, <= 3 trades a day, one per stock, no new entries after a 1.5% loss on the day.
- *Logging:* every filing on a universe stock (news_filings in news.db): the AI's label, whether the rule fired and why not,
  and the move 5, 30, 120 minutes after it and at the close (overnight filings: from the previous close, minutes from the open).

**Gates before any real money.** 1) Six weeks of filings: >= 100 material ones whose move in the predicted direction beats
0.21% on average by the close with t >= 2 (by date), plus 30 AI labels checked by hand: `scripts/news_report.py`.
2) The history check of rule A was planned on the Angel One data, which was deleted on 2026-10-21: it needs that data again
(or a licensed source) before it can run. 3) 60 sessions of this paper account landing within what 1 and 2 predict. Only
then real money, small. Expect 0 to 3 signals a day and many days with none; the hoped-for edge is about +0.25% a trade.


### Angel One as the live data source for the intraday and news engines (2026-10-22; no strategy change)

Angel One's feed is the broker's own: faster than Yahoo, and it carries what Yahoo cannot (price limits, the order book, live
streaming). It serves intraday bars only; Yahoo keeps swing history, fundamentals, results dates, splits, indices and VIX, and is
the automatic backup. The stream and bars are `src/data/angel.py`, `angel_bars.py`; circuit, spread and F&O data `angel_quotes.py`.

- **Stream and shadow run.** At 08:45 the intraday process logs in (TOTP), subscribes the intraday universe and builds 5-minute
  bars from the ticks into `angel_bars`, beside the Yahoo archive. A failed login or dropped stream is retried with growing
  waits and sent to Telegram once a day; after a mid-session reconnect the day's earlier bars are fetched from the candles.
- **When the engines use it.** `ANGEL_BARS=auto` (default): from the first session after at least 5 sessions on which Angel One
  had 95%+ of Yahoo's bars and closes within 0.1% on 95%+ of them (`scripts/angel_report.py`). While the stream is down, or for a
  stock without Angel One bars, the engine reads Yahoo. Each archived bar records its source. Earlier sessions (for the gap rules
  and rule B's time-of-day volume) come from Angel One's own bars, so a bar and its average share a source.
- **News account.** The live price is stored when a filing is first seen. At a fired entry: no buy within 1% of the upper circuit
  (new rule; the old 9%-above-previous-close test remains as the fallback), and the bid-ask spread, circuit limits and the
  futures put-call ratio and open-interest build-up (F&O stocks) are stored on the filing as record-only context. Stocks Angel One lists
  only as BE (trade-to-trade) leave the news universe. An Angel One error never stops an entry.
- **Every account (added 2026-10-22).** The same Angel One data now reaches all five paper accounts, not only the news one:
  fills, valuation and the replay of stops come from Angel One's bars (the bar still forming included, so a stop is seen as soon
  as a real print crosses it), with Yahoo for any stock or moment it does not cover; and every BUY, swing or intraday, is
  refused within 1% of the stock's upper circuit (swing status `SKIPPED_CONTEXT`) and stores a record: bid-ask spread, how lopsided
  the order book is (+1 all buyers), where the price sits in its 52-week range, and the futures put-call ratio and OI build-up. Only
  the circuit check acts on anything. The records are for a later pre-declared test of whether any of them separates winners from
  losers; until that test passes none of them may be used as a rule.
- **Not done.** Paper fills still use the fixed 0.05% slippage: using the measured spread needs the owner's approval, after the
  logged spreads have been read. No orders are ever sent to Angel One.


### Market regime (record-only) and where the AI reads (2026-10-22)

**Market regime.** `src/data/market_regime.py` states the market in three fixed words: trend (Nifty 50 against its 50- and
200-day averages and its 20-session return: BULL, BEAR or SIDEWAYS), risk (India VIX level and its place in its year: CALM,
ELEVATED or STRESS) and today's tone (the share of the streamed stocks above yesterday's close: STRONG at 60%+, WEAK at 40% or
less). Rules are fixed and untuned. It is shown by `/market` on Telegram and stored with every entry (the `market` field of the
entry record on all five accounts). It gates nothing: the pre-declared "no new buys below the 200-day average" test FAILED
(2026-10-09, it halved the all-NSE return), and the daily-type filters tried on intraday (2026-10-19..21) did not help either.
A regime rule is adopted only if a later test, fixed before looking at the recorded entries (for example: net return of entries
made in a BEAR or WEAK market against the rest, 300+ entries, t >= 2.6, both halves), passes. The swing AI already sees the index
and VIX context in its prompt.

**Where the AI is used.** The swing AI re-judging a chart added nothing (2026-10-09), so it is kept to what a chart cannot show.
The AI's job that is measured to read something price cannot show is the filings (news account; `scripts/news_report.py` gates
whether its labels predict the move, down-news included). It now also reads the filings of the stocks the swing account HOLDS
and warns on Telegram when one is material ("YOU HOLD THIS"). That is an alert only: no order follows. If the report shows the
AI's "down" labels do predict falls, a veto on swing buys and a warning-to-sell on holdings is the next step, tested the same way.

## Swing improvements after the first live month: pre-declared test, none passed (2026-10-23)
Why: the account lost about 9% in four weeks (21 live positions: stocks with 3%+ daily volatility lost 12.7% on average,
the calmer ones 2.1%; 13 of 21 buys went in on two days in a falling market; positions of Rs 760-1,900 pay a fixed Rs 16
per sale). `scripts/research_swing_v2.py`: the live configuration (Rs 25,000, 15 x 8.8%, 15% stop, MA200 exit) on all NSE
stocks, 10 years (2,601 stocks, survivorship bias in every row), one change per variant, gate fixed beforehand (Sharpe +0.05
and drawdown no worse and return within 10% of base in the full period AND the last 3 years, both halves positive).

| Variant | Full: return / Sharpe / maxDD | Last 3y: return / Sharpe / maxDD |
|---|---|---|
| base (live) | +349% / 0.93 / -44.7% | +177% / 1.09 / -38.7% |
| volatility cap 3% | +404% / 1.12 / -33.9% | +106% / 0.66 / -36.9% |
| inverse-volatility size | +390% / 1.02 / -45.4% | +169% / 1.04 / -33.8% |
| max 2 buys a day | +245% / 0.80 / -50.6% | +267% / 1.36 / -32.7% |
| max 1 buy a day | +410% / 1.01 / -44.6% | +166% / 0.97 / -37.1% |
| half size while Nifty < 200-day | +374% / 1.02 / -42.9% | +158% / 1.08 / -34.5% |
| 8 positions x 11% | +366% / 0.96 / -44.3% | +209% / 1.26 / -36.3% |

All variants FAILED the gate. The volatility and pacing results flip sign between the windows (noise, not an effect);
8 x 11% is the nearest (better in both windows on return, Sharpe and drawdown, fees 33% -> 20% of capital over the run),
missing only the Sharpe margin in the full period (+0.03 against +0.05). The base itself lost 27% in 2018 and 23% in 2025,
so a -9% month is inside what this strategy does.

**Position-count sweep (`scripts/research_swing_v3.py`, same day, pre-declared gate: Sharpe at least the 15-position run's in both windows, drawdown no worse, and both neighbouring counts also at least as good): no count passed.** n positions of 0.90/n each:

| n | Full: return / Sharpe / maxDD | Last 3y: return / Sharpe / maxDD |
|---|---|---|
| 5 | +233% / 0.72 / -52% | +202% / 1.09 / -42% |
| 8 | +297% / 0.87 / -42% | +211% / 1.19 / -40% |
| 10 | +250% / 0.82 / -51% | +176% / 1.28 / -35% |
| 12 | +325% / 0.95 / -46% | +185% / 1.16 / -38% |
| 15 | +274% / 0.89 / -42% | +186% / 1.17 / -34% |
| 20 | +270% / 0.89 / -47% | +105% / 0.76 / -36% |

No ordering holds across both windows; neighbouring counts differ by 50-75 points of return with no trend, and the live
setting (15 slots x 8.8% under the 90% cap, in practice about 10 positions) gave +349% in the first test against +250% for
10 x 9% here, so differences of this size are path noise. Only the extremes are consistently worse (5-6 positions: deeper
drawdowns; 20: fee drag, fees 14% of capital in 3 years). The position count stays as it is. Conclusion for the swing
account: its parameters sit on a flat, noisy plateau, so more parameter changes will not help; a gain has to come from
information the prices do not contain (results dates, delivery, F&O positioning), tested forward.

**Recorded at every swing entry from 2026-10-23 (no decision uses it; swing-v3 trades are unchanged).** Each BUY's
`context_json` already carried Angel One's spread, order-book balance, circuit limits, 52-week range, F&O put-call and open-interest
build-up, and the market regime. It now also says how near the stock's results are: `results_in_days` (the nearest board
meeting announced in BSE's feed, whose notice gives the date) and `results_filed_days_ago`. The watcher keeps every
results-related notice for every stock (table `filing_notices` in news.db), so the history builds from today; no free
history of results dates exists (2026-10-07). Delivery percentage still needs NSE files downloaded by hand and is not
recorded. Forward test (pre-declared): after >= 100 swing entries, compare entries within 5 days of results with the rest;
adopt a "no buy within N days of results" rule only if the former lose by at least 1% a trade (t >= 2) in both halves.

## Crude oil in the market line, and an oil and gas watch (2026-10-23, swing, technical-v13; NOT backtested)
At the owner's request. (1) Brent crude (Yahoo BZ=F) and its change over the last month are now in the market line the
technical agent reads (PROMPT_VERSION technical-v13; unchanged text when the price cannot be read), in `/market`, and as
`crude_1m` in every entry record (swing and intraday). Whether it helps is judged forward: after >= 100 swing entries, oil-
and gas-linked entries made with crude rising against falling (pre-declared: a difference of 1% a trade, t >= 2).
(2) `src/data/sector_watch.py`: 20 oil and gas stocks that pass the screener but rank below its top 15 are now analysed as
well (tagged `screener+oilgas`). They keep every filter (liquidity, volatility, price above the 50- and 200-day averages,
RSI), the same AI, risk engine and 15% stop; a stock in a downtrend is not added. Reason for caution: the oil and gas
basket returned +477% over ten years against +424% for all NSE stocks, and it lagged by 15 to 44 points in the strong years
(2017, 2020, 2021) while leading by 12 to 19 in weak ones (2018, 2019, 2025), so it is not a free edge. The first
candidates this affects: CHENNPETRO and CASTROLIND, the only two oil stocks above both averages today.

### News-catalyst v3 (2026-10-26): two fixes after three sessions with no entry
52 material filings over 23 and 26 Oct, none traded. Reading each against the day's bars: most good-news stocks really did
fade (SWIGGY -17%, ADANIENSOL -6%, WELCORP -2% by the close), so the gap, breakout and breadth rules were right to refuse
them. Two things were wrong. (1) Rule A's window ended at 10:30, but APOLLO broke out at 11:35 and closed +11.4% (high
+14.8%) and CHENNPETRO broke out at 10:35 (high +5.5%); the window is now 09:30 to 12:00. (2) A filing between 14:30 and 15:30
was assigned to the same session, where rule B no longer takes news and rule A needs news from before the open, so it was
never decided (JSWSTEEL's results, +226% profit, filed at 14:46 on 23 Oct, among them); it now belongs to the next
session and is traded as overnight news. The breadth filter (40% of stocks above yesterday's close at 09:30) is unchanged:
on 23 Oct it read 21% and the stocks it blocked drifted lower. NEWS_VERSION news-v3; judged forward like v1 and v2.
Lesson for the swing account: CASTROLIND was bought directly on 23 Oct and its results (net profit -22.8%) came out on 26 Oct;
a direct purchase has no entry record and no results-date check. It was sold on 26 Oct at the owner's request to fix things.

### Results dates and F&O positioning now refuse entries (2026-10-26, at the owner's request; NOT backtested)
Both were record-only. Each is now a pre-trade check on every long entry that goes through the entry context (status
`SKIPPED_CONTEXT`, renamed from `SKIPPED_CIRCUIT`, reason stored on the order or signal): (1) swing: no new buy when the BSE
feed has announced the stock's results meeting within 3 days (`results_calendar.BLOCK_DAYS`; the CASTROLIND case: bought 23 Oct,
results 26 Oct, profit -22.8%); (2) all five accounts: no long entry while the stock's near-month futures show a short
build-up (open interest rising as the price falls, Angel One `oIBuildup`), which only F&O stocks have. Neither is a prediction:
the first avoids an event the 15% stop cannot protect against (a gap), the second declines to buy into fresh shorting. The
cost is missed entries, so both are counted forward: after 100 skipped entries, compare what the skipped stocks did over the
next 5 sessions with the entered ones; remove a check that skipped winners (average above the entered stocks' by 1%, t >= 2).
Delivery percentage is NOT available from Angel One (the market-data quote has no such field; checked 2026-10-26) and the
portal's pages the bot reads are only Research and holdings; the delivery filter still needs NSE's bhavcopy files saved by hand.

### Swing exits and robustness (2026-10-26, `scripts/research_swing_v4.py`; ideas from the skills.sh backtesting skills)
Same live configuration, all NSE stocks, 10 years. Exits, pre-declared gate (Sharpe +0.05 and drawdown no worse in the full
period and the last 3 years, return within 10%, both halves positive, neighbouring trail also at least as good): **none
passed.** Trailing stops (20/25/30% below the high) and break-even locks (after +10%/+20%) cut the winners the strategy
lives on: full-period returns +220% to +302% against +349% for the live exits, Sharpe 0.75-0.89 against 0.93. Only trail30
beat the base in the last 3 years (+198%, Sharpe 1.24) and lost in the full period. Exits stay as they are.

Robustness of the live base (it makes 34% winners; the median trade is -8.1% and the mean +8.1%, so a few large winners carry
it): shifting every entry one session later changes little (+340% against +349%, Sharpe 0.92 against 0.93; last 3 years
+146% against +177%), so the result does not depend on precise timing. On random halves of the stocks it holds (full period
Sharpe 0.95 and 1.03; last 3 years 0.93 and 1.16). A trade-order Monte Carlo (2,000 draws of 150 trades at 8.8%): total
return 5th/50th/95th percentile +40% / +172% / +429%, worst drawdown median -15%, 5th percentile -26%. For the first 21 trades
(what the live account has made): 5th/50th/95th percentile -9.4% / +13.9% / +48.5%, so the live account's roughly -9% sits
at about the 5th percentile: unlucky or an unfavourable market, not evidence that the strategy has stopped working.

### Loss limits and alpha attribution (2026-10-26; `scripts/research_swing_v5.py`; skills.sh drawdown-circuit-breaker and residual-edge-analyzer)
**Account drawdown halt** (live: 20% from the peak, 30-day pause; the daily 2% limit unchanged): 8%, 10%, 12%, 15% and two other
pauses, pre-declared gate as before. None passed, and the results zigzag with the threshold (full-period Sharpe 1.05 at 15%,
0.87 at 12%, 0.83 at 10%, 1.05 at 8%; live 0.93), which is noise, not a dose-response. dd8 passed its own gate but its
neighbour dd10 did not, so no plateau. The 20% / 30-day halt stays.

**Residual edge** of the live swing strategy against equal-weight baselines (daily returns, OLS with Newey-West errors, 10
years, all NSE stocks; today's listings only, so survivorship flatters both sides): against the all-NSE equal-weight basket,
alpha +5.3% a year (t = 0.97, not significant) with beta 0.81; against Nifty 50 alone alpha +12.9% (t = 1.96) with beta 0.61, which
disappears once the basket is included (Nifty beta -0.02 beside the basket's 0.82). First half of the period alpha -1.4% (t = -0.2),
second half +12.0% (t = 1.6). CAGR 18.6% against 16.8% for the basket and 9.3% for Nifty, at 20.5% against 18.6% volatility.
Reading: nearly all of the return is exposure to the broad NSE (mostly small and mid-cap) market, which explains why a falling
small-cap market produced the live loss; stock selection has not been shown to add anything, matching the earlier finding that
the entry rule adds little over holding the stocks (STRATEGY.md, 2026-09-26). The exits and the sizing are what the evidence
supports; the ranking is not.

### Core index sleeve in the swing account (2026-10-26, owner's decision; `scripts/research_core_sleeve.py`, `src/engine/core_sleeve.py`)
Reason: the residual-edge test found no significant stock-selection alpha, only broad-market exposure. Test: the strategy's
10-year equity curve blended with index ETFs (NIFTYBEES + JUNIORBEES, Yahoo's NIFTYBEES carries a bad split adjustment in
Dec 2019 that was filtered), monthly rebalanced, rebalancing costs ignored. **The pre-declared gate failed** (Sharpe +0.05 and
drawdown no worse in both windows): the blend does not improve risk-adjusted return. What it does is cut risk for less return:

| Core weight | Full 10y: return / Sharpe / maxDD | Last 3y: return / Sharpe / maxDD |
|---|---|---|
| 0% (live) | +344% / 0.93 / -45.3% | +71% / 0.89 / -37.4% |
| 25% | +294% / 0.96 / -41.8% | +64% / 0.93 / -31.3% |
| 40% | +263% / 0.96 / -39.8% | +60% / 0.95 / -27.5% |
| 60% | +222% / 0.93 / -37.1% | +52% / 0.96 / -23.1% |
| 100% | +144% / 0.74 / -34.9% | +37% / 0.84 / -20.5% |

With a midcap core (NIFTYBEES + MID150BEES, since 2019): Sharpe 1.22 -> 1.26 at 25-40%, drawdown -37.5% -> -29%, return +425% ->
+323%. The sleeve was added anyway as a risk preference, not as an improvement: `CORE_SLEEVE=NIFTYBEES:0.10,MID150BEES:0.15` (25%
of equity; the stock-picking sleeve keeps at least 40%). The ETFs are bought toward their share whenever cash allows (not
within 25% of target, 3% cash reserve, at least Rs 1,500 a buy), never analysed and never sold (no AI, no trend exit, a 90%
stop and 10x target that cannot trigger). Judged forward against the swing account's own picks; remove it with an empty
`CORE_SLEEVE`. `scripts/context_report.py` splits the swing entries by the recorded context fields (market regime, crude, results
timing, F&O, order book, 52-week position, spread) for the forward tests; it prints no verdict under 100 entries.

### Paper accounts against a replay of the same sessions (2026-10-26; `scripts/reconcile_paper_replay.py`, read only)
Question: are the intraday paper losses the rule's, or the execution's? The live engine and paper broker were replayed over
the archived final 5-minute bars, one session at a time on that session's live universe in its live order (the engine
takes breakouts in download order and stops at 5 positions, so order decides which stocks are bought), and each paper
trade was matched to the replay's by date and stock. Thresholds were written in the script before the first run (skills:
backtest-vs-broker-fill-reconciliation, order-book-and-intrabar-price-path-modeling).

**ORB, 18 sessions (2026-09-29 .. 10-26), 122 paper trades:** 92 matched, 30 paper only, 28 replay only.
- *Prices are not the problem.* Matched trades: median entry difference 0.000%, mean net difference -0.007% a trade (t -0.6
  by date), same exit reason 99%. E1 and E2: no. No exit bar touched both the stop and the target (0 of 46).
- *Decisions are.* 39% of distinct entries were taken by only one side (E3, pre-declared limit 10%: MATERIAL). The live
  engine decides on bars as served during the session; the replay on the final, revised bars. A signal that exists in one
  version of the bars and not the other, plus the 5-position limit filled in download order, changes which stocks are
  bought. Rate before the Angel One switch 36% (44 of 122), after it 50% (14 of 28): no improvement yet (small sample).
- *Not pre-declared, a lead only:* the matched trades lose -0.067% a trade (Rs -367 over 92); the trades only one side took
  lose -0.64% (paper, 30) and -0.47% (replay, 28). Breakouts that do not survive a bar revision look like the worst ones.
  58 trades, untested: to be checked as a pre-declared test once more sessions accumulate (the engine already records
  `seen_volume`, `final_volume` and `final_signal` per signal).
**Gap-and-go (7 trades) and gap-only (25):** 6 and 19 matched, too few for a verdict (< 30); rerun as trades accumulate.
Reading: the ORB loss is the rule's (matched trades lose with identical prices), and the live/replay split adds noise of
its own; neither fills nor slippage explain it. Rules unchanged.

### Review against the skills.sh research skills, and the fixes (2026-10-26; no rule changed)
Checked against `paper-trading-and-forward-test-protocol`, `live-vs-backtest-drift-monitoring`, `ml4t-deflated-sharpe`,
`ml4t-meta-labels` and others (skills.sh, not kept in the repo). Found and fixed:
- **Rule changes went live without a version bump:** the 500-stock universe (10-19), the upper-circuit skip (10-23) and the
  F&O short build-up skip (10-26) ran under orb-v3 / gapgo-v1 / gaponly-v1, and the results-date and F&O checks and the
  core sleeve under swing-v3. Bumped to **orb-v4, gapgo-v2, gaponly-v2, swing-v4** (labels only; nothing trades differently).
- **No forward-test protocol:** every account changed rules mid-run, and only news had go/no-go criteria. Now
  `docs/trading/forward-tests.md`: versions frozen from 2026-10-27, test length from a power calculation, GO / REDESIGN /
  INVESTIGATE decided in advance, enforced by `scripts/forward_test_report.py`. Intraday paper keeps running whatever the verdict.
- **Variants tried were not counted:** `docs/trading/research-trials.csv` registers 69 intraday variants since 2026-09-25.
  Read against them (`src/research/significance.py`), the results-day lead R4 (t 1.5) has a deflated probability of 0.20
  (69 trials as independent) to 0.47 (10 really different ideas): not evidence of an edge yet, only a lead.
- **The news AI was never judged as a filter:** `scripts/news_report.py` now compares what it calls material with what it
  sets aside. First 4 sessions (29 material filings): material filings move about twice as much (|close| 3.9% against
  2.1%, t 2.7 by filing) but the AI's direction is a coin flip (52% right, -0.71% in its direction). It finds the news
  that matters; it does not yet know which way it goes. Too few to act on; rerun as filings accumulate.
- **Signals that vanish on the final bars were recorded but never watched:** the forward report flags more than 10%
  (ORB since 10-19: 8 of 37, 22%). Data limits that no code fixes are listed in the protocol.

### Code review fixes (2026-10-27)
A two-axis review of the whole code base against the docs (standards, and STRATEGY.md) found one rule the code did not keep:
- **Stop-out cooldown (swing-v5):** STRATEGY.md says a stop-out is not re-bought for 24 hours, but the code only blocked a
  second buy within 24 hours of our own last BUY order. The paper broker closes a stop by itself and writes no order, so a
  stock stopped out after more than a day in the position could be bought straight back. `_in_cooldown` now also reads the
  broker's closed trades for a STOP within the cooldown. Bumped before the 2026-10-28 freeze, so no forward-test time is lost.
- Not rule changes: swallowed errors in the candle retry, the results-date check and two best-effort helpers are now logged;
  stale comments (rule A's window, gapgo-v2, the ORB entry price) corrected. The results and F&O checks still fail open when
  Angel One is down, as the entry-context design intends; the results check now logs that it did not run.

### News-catalyst v4 (2026-10-28): the stop band holds the stop instead of refusing the trade
Six sessions under v1-v3 (21-28 Oct): 705 filings, 125 material (100 good news, 25 bad), no entry. Where the good-news
filings stopped: gap outside 0% to +8% (36), no breakout by the window's end (23), stop outside 0.6-3% (8), rule B's
first bar under +0.75% (8), never decided (13, mostly filed after 14:30 before v3 rolled them over), breadth (3), the order
book (1), seen too late (1). Two of those filters refused trades for reasons that are not the news idea:
- **The stop band refused the strongest reactions.** Big news makes a wide opening range, so the range low sits more than
  3% under the breakout; the three such stocks with a measured move closed +7.3% on average from the filing. v4 keeps the
  setup and puts the stop at the band's edge (3% below the entry, or 0.6% for a too-tight range). Sizing is by risk, so a
  wider stop already means fewer shares.
- **The order-book balance veto** reads one snapshot of the book: ATHERENERG was refused at -0.304 against -0.30 and rose
  6.3%. Dropped; the balance is still recorded. The spread veto (an execution cost) stays.
Kept: the gap floor of 0% (the 9 good-news stocks that gapped down fell 6% on average by the close), the breakout, rule B
and the breadth filter (it refused falling stocks on 23 Oct). These counts are context from six sessions, not evidence of
an edge; v4 is chosen so the account trades and the idea gets tested. Judged like every account under
`docs/trading/forward-tests.md` (GO / REDESIGN / INVESTIGATE, test length from the power calculation); registered in
`docs/trading/research-trials.csv`. NEWS_VERSION news-v4, live from 12:45 on 28 Oct.

### House-call exits: the reader keeps ended calls, and swing-v6 follows them (2026-10-29, at the owner's request; NOT backtested)
(1) A reader fix, no rule change. Since about 27 Oct the portal shows an ended call with "Stoploss Hit" or "Target Hit" in
CallType, where "buy" or "sell" was. Only "book profit" was accepted, so every stopped call was skipped ("unusable CallType")
and the stored history kept such calls open forever. That is why only BOOK PROFIT exits were ever seen: the survivorship in
the house-call scoring came from our reader, not the portal. Both labels are now read as the end of the call (`EXIT_LABELS`).
(2) swing-v6 (`house_calls.house_exit`, `HOUSE_EXIT`, default on): a held stock is sold, whatever the AI says, when the
broker's Swing Trade / Momentum / Stellar Pick BUY call on it ended (stop, target or profit booked) in the last day and after
we bought. Not while a newer call on the stock is open; never on an Intraday call (a same-day trade is no reason to sell a
holding); not on a call that ended days ago (acted on as news, so a restart does not sell on old exits). Asked for after
CHENNPETRO (bought directly on 23 Oct) fell back from +5.7% to +1.2%. The only two past cases argue against it: CHENNPETRO's
Momentum stop (1474) broke two hours after our buy, and following it would have sold at 1444-1462 against 1497 now; on
LAURUSLABS the desk booked profit at 2094 on 27 Oct, and it is 2168 now. Two cases are not evidence either way. Judged
forward against holding: after >= 30 house exits, compare the exit price with the stock's price 5 and 20 sessions later;
switch it off (HOUSE_EXIT=false) if holding did better by 1% a trade or more (t >= 2).

### Full account analysis and the fixes that followed (2026-11-03; no trading rule changed)
All five accounts were read from their databases and every recorded signal was scored on the bars (exploratory, registered as A1
in the trial register). Down Rs 1,890 (-1.5%) on Rs 1,25,000 while the Nifty 50 rose 3.6%; fees alone were Rs 1,221. The ORB loss is
costs: about +0.08% a trade before 0.21% of costs, +0.04% over the median stock in the same minutes (t 1.2), correlation 0.73 with the
day's drift. Swing's 7% win rate only counts closed trades: 11 of 27 win with the open ones (backtest 34%). Gap-and-go's live
+0.68% (21 trades) sits on -0.09% for the same rule over all 69 archived sessions.

**The 09:30 step read Yahoo, not Angel One (a data fix, not a rule change).** The stream logs in at 08:45 and starts a backfill.
Before the open a stock's request for today's range fails, and three tries on every stock kept `AngelStream.ready()` false until
about 10:05, so every 09:30 entry decided on Yahoo's bars. Signals before 10:05 vanish on the final bars 26% of the time (entries
27%), after it 8% (entries 13%). All 491 stocks still got 75 of 75 bars from the stream, so no data was lost. Before the open a stock
with history is now skipped. Expected, checked by `scripts/shadow_report.py`: the entries' vanish share falls to the 10% limit of the
forward-test protocol. It also resolves part of ORB's INVESTIGATE flag by construction, since the final bars are Angel One's too.

**Reboots.** About 13 since 2 Oct, 9 in market hours. The system logs them as crashes: the journal stops with no out-of-memory, panic
or hardware message, and the machine returns 1 to 6 minutes later (on 28 Oct a service watchdog timed out first). That reads as the
whole machine freezing, cause unknown; it is not the bot. On 16 Oct the engine was down over the 15:15 square-off and 8 positions were
held over the weekend (ORB -445, gap-and-go +94, gap-only +432), which flatters gap-only: without them it is -0.35% a trade, not -0.01%.

**Watchdog** (`scripts/watchdog.py`, `src/ops/watchdog.py`, cron every 2 minutes): restarts a stopped bot, says the machine restarted,
warns of a loop that stopped reporting (`logs/heartbeat-*`, written since this date), a research watch not started by 09:20 and 11:00,
and positions still open after the square-off. A dead machine cannot report itself: that needs an outside check.

**Record-only tests, gates fixed before any of their evidence; evidence counts from 2026-11-04** (`src/research/shadow.py`):
- S1, breakouts on news: every ORB signal, taken or skipped, with a material good-news filing published before the signal, against
  the rest. Needs 100 signals on 30 dates, mean net > 0, date-clustered t >= 2, both halves > 0 and better than the rest. A pass
  makes it a candidate for orb-v5. So far (seen, not evidence): with news -0.64% on 8 signals, the rest -0.05% on 992. An earlier
  look gave +0.39% on 21 only because it mixed versions and did not require the news to come first.
- S2, the AI against the rule: where they disagree on a new entry, the AI's side must beat the rule's by 1% over 20 sessions (t >= 2)
  after 100 disagreements. Otherwise the AI is a candidate for removal from buys. So far it agreed with the rule's BUY in 2,452 of 2,464
  decisions, and confidence did not order 5-session returns.

**Minimum position size and high-VIX sizing: not adopted** (`scripts/research_swing_v6.py`, `research_swing_v6b.py`, gates fixed before
running). Half size above India VIX 18, 22 or 26 failed (full-period Sharpe 0.75, 0.83, 0.93 against 0.93). A Rs 1,000 minimum ticket
passed its gate (+456% against +349%, Sharpe 1.04 against 0.93; last 3 years 1.45 against 1.09), and a second pre-declared test of that
pass failed it. Sharpe zigzags with the threshold: 700: 1.05, 800: 1.19, 900: 1.00, 1,000: 1.04, 1,100: 0.94, 1,200: 0.86, 1,300: 0.94. At
Rs 20,000, 35,000 and 50,000 the full period is worse with it (0.95, 0.96, 0.97 against 1.00, 1.01, 1.00). The small buys did do worse
(+3.6% against +9.4% a trade), so the idea is not absurd, but the size of the gain was path luck. The lesson reaches past this test:
**with 15 slots, a small change to which trades are taken moves the 10-year result by about 100 points of return and 0.1 to 0.2 of
Sharpe** (the unchanged rule alone gives +349% to +415% across account sizes). A gate on one path can pass by chance, so a swing
variant must also survive neighbouring values and account sizes, and a gain inside that band is not evidence.

### Trade-to-trade stocks and the 9 stocks without Angel One bars (2026-11-03; orb-v5, gapgo-v3, gaponly-v3, news-v5; live 2026-11-04)
Nine of the 500 INTRADAY_UNIVERSE stocks had no Angel One bars, so they were read from Yahoo. DIACABS, E2E and LOTUSDEV are plain -EQ
stocks again: they needed only a fresh token list, which a process that runs for days never got. ICICIPRULI was renamed ICICILIFE (ICICI
Life Insurance). HFCL, MILKYMIST, MOREPENLAB, STLTECH and TBZ are listed only as -BE, the trade-to-trade series: every trade is delivery, so a
position cannot be squared off the same day, and the intraday accounts were paper-trading what real money could not. ORB and gap-only
hold 7 past trades in these five (+204 and -125); the exchange moves stocks between series, so which were BE on the day is not known.
The instrument list now covers -BE as well and is read fresh daily and at each login, so all of them get Angel One bars, and swing, which
takes delivery, may still hold them. The intraday accounts refuse a trade-to-trade entry, recorded as SKIPPED with the reason; the check
holds even when quotes fail. A skip is a rule change, so all four versions moved and their forward tests restart on 2026-11-04, the
session the 09:30 feed fix also starts. Lost: five dates of evidence. The first fresh list shows 7 of the 500 as trade-to-trade: those five plus
OMNI and RAMBHAJO. OMNI gave gap-and-go +8.6% and gap-only +11.9% on 22 Oct, which is why this check belongs before reading those accounts.

### What follows a filing, and holding good results for days (2026-11-03; S3, S4; record only, Angel One bars and exchange filings only)
Every labelled filing is followed from the first Angel One bar after we saw it (`src/research/shadow.py`). S3 splits it by kind against the
median stock. S4 is the test: buy material good results and hold 5 sessions (1 and 3 are shown, not judged), net of delivery costs (1.05%
on a Rs 2,200 position), judged after 100 results from 2026-11-04: mean net > 0, excess over the median stock > 0 with date-clustered t
>= 2.6 and both halves > 0. A pass makes it a candidate rule for the ORB account; decision by 2027-02-28, which covers the next results season.
It runs forward only: the BSE feed serves only the latest filings, so our dates begin 2026-10-21, and Yahoo's are not used. A history
test would need a results file downloaded by hand from NSE (its terms forbid automated collection) and the Angel One downloader rebuilt.
First look, seen, not evidence (8 sessions, a market that rebounded 4.5% after 23 Oct): results good news, to the close, -0.62% against the
median stock on 74 filings (t -1.6); held 5 sessions, about flat net but -1.54% against the median stock on 19 filings over 3 dates. Nothing here
supports buying good results straight after the filing. The news rule's 7 fired signals, which also wait for a price breakout, are too few to read.

### Holding after a strong reaction to results: pre-declared test FAILED (2026-11-03; H1; no rule changed)

Gate and method are in `scripts/research_results_hold.py`, declared before any result was seen. Angel One daily candles, 401 of today's
listed stocks, June 2016 to November 2026; dates from the cached Yahoo file only. Costs 1.05% a round trip. Excess is net of costs, less the
median stock over the same days. t is clustered by calendar month. No cell of the nine passed.

| Reaction | Hold | Trades | Net | Excess | t | Placebo excess |
|---|---|---|---|---|---|---|
| 2% | 5 | 2,367 | -0.58% | -0.39% | -1.6 | -0.75% |
| 2% | 10 | 2,363 | -0.08% | -0.07% | +0.1 | -0.51% |
| 2% | 20 | 2,353 | +0.75% | +0.34% | +0.3 | -0.06% |
| 5% | 5 | 1,162 | -0.31% | -0.13% | -1.1 | -0.78% |
| 5% | 10 | 1,160 | +0.30% | +0.20% | +0.7 | -0.46% |
| 5% | 20 | 1,154 | +1.25% | +0.84% | +1.5 | +0.24% |
| 10% | 5 | 318 | -0.37% | -0.12% | -1.7 | -1.29% |
| 10% | 10 | 318 | +0.51% | +0.37% | -0.1 | -0.82% |
| 10% | 20 | 316 | +1.30% | +0.87% | +0.6 | +0.29% |

The dates are sound: the median reaction is 1.6 to 2.2 times an ordinary day's in every year, so this is a failure of the rule and not of
the data. The closest cell (5%, 20 sessions) needed t 2.6 and has 1.5; its mean falls from +0.84% to +0.50% without its best 1% of trades,
its median is +0.31%, and it wins 52% of the time. Today's listings only, which flatters all of this. Every cell beats its placebo, so a
reaction on results does last longer than one on an ordinary day, but not by enough to pay for itself reliably. Retesting a neighbouring
rule on the same data would be searching, not testing. The candles were deleted as declared; S4 keeps recording on real filings at no cost.

### Same-day trades on filings: which side, given how far the price has moved (2026-11-03; S5; record only, three rules)

Declared before any of the three was measured; the first-look figures of S3 had been seen. Plain candles cannot show what a filing says, so this
is the intraday family that does not repeat the price-pattern tests. Each stock's first material filing of a session (the existing test in
`src/news/labels.py`, unchanged) enters at the open of the first Angel One bar from 09:20 to 14:30 after we saw it, in that session or
the next, and exits at the last bar before 15:15. No stop. A bar locked at a price limit gives no fill. "Ahead" is the stock's move since the
previous close at entry, less the median stock's.

- F1, not priced in: good news, ahead by under 1%, long. Reason: the market has not acted yet.
- F2, overreaction: good news, ahead by 3% or more, short. Reason: the crowd overpays for headlines.
- F3, bad news: short, however far it has fallen. Reason: bad news may keep drifting.
- Good news between 1% and 3% ahead is not traded.

Gate, for each rule on its own, evidence from 2026-11-04: at least 100 filings over 30 dates; mean net > 0 after 0.21% costs and after twice the
slippage; excess over the median stock > 0 with date-clustered t >= 2.6 and both halves > 0. A pass makes the rule a candidate for
paper trading in the ORB account, never more. Thresholds and hours do not change after this point; a change is a new test on new data.
30 dates cannot arrive before mid-December, and quiet weeks between results seasons will slow it. If a rule has not reached its count by 2027-02-28 it
is reported as unproven, not passed. Live trading is not touched, so no version moves.

### The record-only tests track themselves (2026-11-03; no trading change)

The owner should not have to remember them. The intraday bot starts `scripts/shadow_report.py --notify` at 16:30 on each trading day, or on its return if it was down then (`src/ops/shadow_watch.py`). It sends S1, S2, S4, S5's three rules and the 09:30 feed fix to Telegram, sends a separate alert when a test reaches a verdict, and tells the owner if the report fails. `/shadow` answers with the latest report. It runs in its own low-priority process, reads the databases and sends messages only: a pass switches nothing on.

### Profit drift after results (2026-11-04; S6; record only); the insider test is not built

From the research search (Harshita, Singh & Yadav 2018: Nifty 500, 2002-2017; the top tenth of earnings surprises beat the market by 3.4% over days +2 to +64, before costs. Gupta & Dhusia 2021, on 100 firms, found no such drift). S6 scales the quarter's profit rise over a year earlier by market value, using the unit written in the filing. At least 1% of market value counts: about the top 13% of 107 filings already seen, measured without looking at any return. Bought at the open of the session after the first one that could react, held 60 sessions, Rs 2,200 delivery costs. A split-sized overnight move drops the trade. The market value is read near the filing and kept, from Yahoo as the live materiality test does; it is taken after the reaction, where the paper's is taken before.

Gate, evidence from filings of 2026-11-05: at least 100 finished trades over 20 entry weeks; mean net > 0; excess over the median stock > 0 with t >= 2.6 clustered by entry week and both halves > 0. A pass makes it a candidate for paper trading in the ORB account. Holds overlap, so even this t is generous. About 13% of filings qualify, so 100 trades needs several results seasons; a verdict is not expected before the second half of 2027.

### Holding after an analyst earnings surprise: pre-declared test FAILED (2026-11-04; H2; no rule changed)

Gate and method are in `scripts/research_earnings_surprise.py`, declared before any result was seen. Angel One daily candles; dates, reported EPS and estimates from Yahoo, with the owner's agreement. 355 stocks of today's list, so stocks that later left it are missing; 7,648 tradable results from 2016-07-13. Entered two sessions after the date, 1.05% round-trip costs. The data check passed: the top tenth of surprises reacted +2.31%, the bottom tenth -1.96%, t +10.3, so the surprise numbers do carry information.

The cell judged, top 10% held 60 sessions: 638 trades, net +5.77%, +2.21% over the median stock, t 2.1, first half +3.32%, second +1.66%, deflated 0.24. It fails t >= 2.6. Most of the net is the market rising, not the signal. Its neighbours are weaker or no better: top 10% held 20 +0.00% (t -0.3) and held 40 +0.93% (t +0.3); top 20% held 60 +1.64% (t 2.5, deflated 0.38), which is not a second chance, as only one cell was to be judged. The bottom tenth trails at every hold (-0.87% at 60, t -0.8), the expected direction, and is not significant. The excess appears mostly late in the hold, so it is not a clean drift from the day of the news. This is suggestive but below the bar, and 201 variants had been tried across the project by then. Holds overlap, which makes even this t generous. Both downloaded files were deleted as declared. S6 goes on watching a similar idea forward in time on real filings.

The insider test is not built. The search suggested following insider selling (Krishnan & Rangan: -7.32% over 12 months after sells, against -0.90% after buys, before costs). The filing feed does not carry these trades: it holds a handful of takeover-code disclosures and offers for sale, and the labels cannot be trusted to say which way those went. NSE's terms forbid automated collection, and BSE's page refused us and its terms could not be read. A test on this feed would record noise, so it waits for a licensed source.

### Why gap-only loses: read-only analysis (2026-11-04; A2; nothing adopted)

The rule replayed on 68 sessions of saved bars, 705 signals, next-bar entry, stop first, 0.21% costs: gross -0.06%, net -0.27% a trade (date t -1.2), 57% stopped, most of those before 10:00. About 70 slices were read, so about 4 would look significant by luck.

Not the cause: the stop (no stop, to the close: gross -0.25%); the position limit and its list-order choice of stocks (signals skipped when full -0.54%, those taken on the same days -0.57%); fills (entries within 0.01% of the replay; stops 0.11% beyond their level, worst MRPL -1.4%). Fees are not the whole cause, as the rule loses before them. Gap size, price and liquidity show no steady pattern.

Leads, unproven. Days with more than 10 gappers: -0.43% a trade, date t -4.1, both halves negative, against +0.13% on the other days (date t +0.4; random day splits match the gap 0.4% of the time). The market also fell more after 09:30 on those days (-0.27% against -0.03%). The good side is weak: at a limit of 12 gappers instead of 10 it turns to -0.14%, and without its three best stocks it is negative. A stock up over 3% the day before: -0.62%, date t -2.8. A stop under 0.5% away is hit 90% of the time but loses about the average, so widening nothing here would change much. Live trades on crowded days: -Rs 787 on 36; on the others +Rs 33 on 16 (without 16 October; these overlap the sample, so they are not separate evidence). The bot saw only 103 of the replay's 172 gappers from 12 October; the 09:30 feed fix from 2026-11-04 should close this and the tracker reports it.

### Gap-only changed at the owner's request (2026-11-04, gaponly-v4; live from 2026-11-05; NOT proven)

The owner chose to change the account directly to cut its losses, against the recommendation to test first. Two refusals, recorded as SKIPPED with the reason: no entry on a day more than 10 stocks gapped up at least 2%, and none in a stock up more than 3% the session before the gap. If a previous close is missing for over half the stocks scanned, the crowd cannot be read and it does not trade that day. The stop, the sizing and everything else stay.

Replay on the same 68 sessions the idea came from, so it flatters: -0.27% a trade on 705 becomes +0.44% on 151 (date t 1.2, both halves positive). The limit is on a cliff: 11 gives about zero and 12 loses. Expect about a fifth of the signals and fewer trades.

Gap-only is no longer the plain control, so `scripts/compare_gap.py` no longer judges gap-and-go's timing edge from 2026-11-05: its earlier comparison stands as history, and the refused signals stay recorded should a control need rebuilding. The forward test restarts from 2026-11-05 with its usual verdicts.

### Broker-calls paper account (2026-11-05, calls-v1; live from 2026-11-06; NOT proven)

The owner chose to give the broker's intraday calls their own paper account with Rs 30,000 (`broker_calls.db`, `src/intraday/calls.py`). A first look had just found nothing either way, so this measures the calls and is no finding that they work. Every open Intraday BUY call published that day is bought at the next 5-minute step. It is refused, with the reason recorded, only when the price is already past the call's stop or target, 5 positions are open, or the size rules cannot buy a share (one share above 20% of equity, or no cash). No entry after the 15:00 bar. It leaves at the call's stop or target, when the broker closes the call (sold at the market price on the step that sees it), or at 15:15. Sizing and the 2% daily-loss limit match the other intraday accounts. SELL calls are not traded, as the paper account can only buy; `scripts/score_house_calls.py` still scores them.

It depends on the research watch: one OTP on Telegram each day through `/research_start`, then a read every 10 minutes. No read means no entries, and it alerts. The read can make entries up to about 15 minutes later than a call, and a stock outside the 500 has Yahoo's bars as the backup, as ORB's added stocks do.

First look before it started (saved Angel One bars, stop first, 0.21% costs, entry on the first bar after publication, the broker's "book profit" exit taken at its stated price): of 35 BUY calls, 15 were read while open and could be scored: 11 won, average win +0.34%, average loss -1.05%, mean -0.03%, date t about -0.2 on 6 dates. 9 were read only after closing and left out; 10 had no bars; 1 was still open. 8 SELL calls: mean -0.28%. Too few to judge either way.

First verdict at 100 finished trades. Before any real money it must meet the project's bar: at least 300 trades, t >= 2.6, both halves positive, positive at twice the slippage.

### Six new intraday ideas for the ORB account: pre-declared test (2026-11-06; N1-N6; result below when run)

Asked by the owner after ORB's 173 live trades lost Rs 1,739 (-0.20% a trade, its 8-year test said -0.23%). Declared at 11:00 IST on
2026-11-06, before any of the data was downloaded: rules, data and gate are in the docstring of `scripts/research_new_intraday.py`
and do not change after this point. Angel One 5-minute bars from 2018-01-01, the 200 most liquid stocks of the live feed plus
NIFTYBEES and the Nifty 50. Each rule on its own: >= 300 trades, mean net > 0 with date-clustered t >= 2.6, both halves > 0, > 0 at
twice the slippage, and (stock rules) excess over the median stock with t >= 2. A pass is a candidate for the ORB account in paper
(orb-v6), the owner's decision.
- N1 52-week high breakout above VWAP. N2 the day after an unexplained volume shock. N3 NR7 day, then an opening-range breakout.
- N4 afternoon strength into the close. N5 exhaustion short after a 12% three-day run. N6 Nifty's first half hour sets the side
  of NIFTYBEES for 14:45-15:15 (intraday market momentum).
- Added at 11:07, still before any data was downloaded, at the owner's point that today's market may behave differently from
  2018's: each rule is also judged on sessions from 2024-11-20 only (SEBI's F&O curbs): >= 150 trades, net > 0 with t >= 2.0,
  both halves > 0, > 0 at twice the slippage, excess > 0 with t >= 1.5. A rule passing only there is a weaker candidate, for paper
  only. Net by calendar year is printed for every rule.

### E2, E4, E5 screens on the data at hand, and S7 (2026-11-06; owner's approval; nothing adopted)
Angel One refused every candle request after the morning's reboot, so the owner asked for the approved experiments on the data at
hand: the saved bars (72 sessions, mostly Yahoo, 501 stocks) and Yahoo's hourly Nifty and NIFTYBEES (about 3 years). Rules and screens
were written into `scripts/research_yahoo_experiments.py` before it ran; a screen only qualifies a rule for the 8-year Angel One test.
- **E4, ORB changes against the live rule on the same stock-days** (base 7,725 signals, gross +0.079%, net -0.127%). A 5-minute
  opening range (E4a) loses less, +0.041% a date (t 2.7, both halves), but still -0.087% a trade: dropped, as the screen also needs
  net > 0. Break-even stop after +1R (E4b) +0.004% (t 1.2) and a one-hour time stop (E4c) -0.014% change nothing.
- **E5, sector-led ORB:** -0.094% a trade, -0.026% a date against the live rule's signals on the same dates (t -0.8).
- **E2, the noise-area trend rule on NIFTYBEES:** 366 trades, gross +0.041%, net -0.165% (t -8.4), negative in both halves, both
  sides and every year. The US result does not carry over at hourly checks.
- **S7, record only** (`results_gap_trades` in `src/research/shadow.py`, in the 16:30 tracker): the live gap-and-go rule on a session
  only when the stock's results were seen between the previous session's open and this one's. Gate fixed now: 100 signals on 30
  dates, net > 0 with date t >= 2, both halves > 0, > 0 at twice the slippage; evidence from 2026-11-09. Before it, on the
  saved Angel One bars: 9 signals, +0.92% a trade, 7 won (seen, not evidence). A pass makes it a candidate rule for the ORB account.

### Angel One's real intraday fees, and ORB changed to the 5-minute range (2026-11-06; orb-v6; live from the restart that day)
**Fees.** The owner asked whether the fees match Angel One's. They did not: brokerage was the lower of Rs 20 or 0.03% a side, Angel
One's schedule since 2025-11-17 is the lower of Rs 20 or 0.1%, at least Rs 5 (its pricing page, read 2026-11-06), and its NSE
transaction charge is 0.0030699%, not 0.00297%. STT 0.025% on sells, stamp 0.003% on buys, SEBI Rs 10 a crore and 18% GST matched;
there is no intraday DP or clearing charge. A round trip on Rs 5,000 costs 0.27%, not 0.11%; on ORB's average Rs 3,738 position
0.35%; on Rs 1 lakh about 0.08%, because of the Rs 20 cap. `intraday_fees` now follows Angel One (every intraday account, from the
restart). Recorded trades keep the fees they were charged. Repriced at Angel One's schedule: ORB -Rs 1,739 becomes -Rs 3,261,
gap-and-go +413 becomes +116, gap-only -367 becomes -924, news +569 becomes +490. Every intraday research figure above used about
0.21% a round trip; at these position sizes the real cost with slippage is about 0.37%, so every one of those rules is worse than
recorded. Small positions are the dearest way to trade intraday at this broker.

**orb-v6, at the owner's request (NOT proven).** The breakout account's range is the 09:15 bar alone; the first close above its high
from 09:20 to 14:00, above VWAP on 1.5x the earlier bars' volume, with the bar 0.3-2.5% wide; stop at its low; no target; out at 15:15
(`strategy.find_orb_setup`; `find_setup` keeps orb-v5 for the replays). Evidence: screen E4a only, which lost less than orb-v5 on the
same 72 sessions (+0.041% a date, t 2.7, both halves) and still lost money. The forward test restarts from 2026-11-09 against -0.25%
a trade (E4a recosted); the rest of 2026-11-06 trades under orb-v6 but is not counted.

### Clean-up (2026-11-06; no trading rule changed)
Finished one-off research was removed, its results staying in this file and in `docs/trading/research-trials.csv`. The code is in
git at commit 7d4673e: `scripts/research_swing_v2.py` to `v6b.py`, `research_core_sleeve.py`, `research_results_hold.py` (H1),
`research_earnings_surprise.py` (H2), `research_intraday.py` with `src/research/intraday_hypotheses.py` (the Phase 2 and ORB-tune
ideas), and `scripts/compare_gap.py` with `src/research/gap_compare.py`: gap-only stopped being gap-and-go's control with
gaponly-v4. Their tests went with them, and so did the cached data only they read (`research_cache/ranked_nse_10y.pkl`,
`signals_table.csv`, `results_dates.json`). An audit found no unused module, function or setting in the running code.

### ORB account history reset (2026-11-06, after the close; at the owner's request)
The ORB account (`intraday.db`) starts again at Rs 25,000 under orb-v6: its trades (174, -Rs 1,739 as recorded, -Rs 3,261 at Angel
One's fees), open positions and recorded signals (2,618) were cleared after the 15:15 square-off. Every saved bar (`intraday_bars`,
`angel_bars`) and the daily stock lists (`intraday_universe`) were kept. The full database before the reset is in
`backups/intraday-before-reset-2026-11-06-*.db`. The orb-v1 to orb-v5 figures in this file and in the trial register stay as the
record. S1 (breakouts on news) restarts on orb-v6 signals: its earlier evidence was orb-v5 signals, which the reset removed.

### Broker-calls account sizing (2026-11-06; calls-v2; live from the restart at 15:20)
At the owner's request: 3 positions sharing Rs 28,000 of the Rs 30,000, each up to 28/90 of equity (about Rs 9,333), with the rest
kept as cash for fees and slippage. The shared intraday setting (5 x 20%, about Rs 6,000 each) had left most of the balance idle:
the broker publishes 2-3 Intraday calls a day, and MANKIND was bought as 2 shares (Rs 5,035) with Rs 24,900 unused. The 0.5% risk
rule still caps a call with a wide stop. A rule change, so the forward test restarts from 2026-11-09 under calls-v2.

## Gap-only sizing: the qualifying stocks share the cash (gaponly-v5, 2026-11-06)

After the v4 filters most days leave only one or two gap-only stocks, and each was still capped at 20% of equity, so on
2026-11-06 the account bought BHARTIARTL x2 and MPHASIS x1 (about Rs 6,800 of Rs 24,600). From gaponly-v5 the stocks that
qualify at the 09:30 step are bought together and share 98% of the free cash evenly (never less than 20% of equity each).
The stop-loss limit is unchanged: a stop-out still costs at most 0.5% of equity, so a tight-stop stock is not made bigger
than that allows. Entries, exits and filters are unchanged. The owner's decision, not tested; it scales profit and loss
alike and cannot make the rule profitable by itself. Forward test of v5 from 2026-11-09.

## N1-N6 on 8 years of Angel One bars: none passed (2026-11-06)

The pre-declared test (declared 11:00 IST, rules unchanged) ran on 200 stocks plus NIFTY and NIFTYBEES, 2,193 sessions
2018-01-01 to 2026-11-06, at Angel One's real fees (0.271% at Rs 5,000) plus 0.10% slippage a round trip. Net a trade:
N1 -0.42% (6,562 trades), N2 -0.44%, N3 -0.38%, N4 -0.25%, N5 -0.20% (923 trades, t -2.2), N6 -0.37%. Every rule lost in
both halves, at twice the slippage and in almost every calendar year; the recent-market route (from 2024-11-20) found none
either. Before costs only N4 (+0.12%) and N5 (+0.18%) were positive, far below the 0.37% cost of a round trip at this
account size. Candidates: none. Bars kept in research_cache/angel5m/.

### Gap-and-go retired; four multi-day gap rules tested and failed (2026-11-09, G1-G4; at the owner's request)
The owner asked for a different strategy for the account or its removal after 37 live trades (19 won, 18 lost, a net loss). The
live result matched its 8-year test: gross +0.15% a trade against costs of 0.21% (0.27-0.37% at Angel One's real fees on Rs 5,000).
Published evidence is thin: SEBI's July 2024 study of individual intraday equity traders found about 71% lost money, costs added
57% to the losers' losses, and the most frequent traders did worst; a CMT study found next-day continuation after a gap-up not
profitable; an Indian study found overnight returns do not reverse, which argues against gap-down bounces.

Since the intraday cost is paid every trade, the same trigger was tried held for days, where one round trip of costs meets a move of
several percent (`scripts/research_gap_swing.py`, rules, data and gate declared in its docstring before any result). 10 years of
daily bars, 1,920 NSE stocks, Rs 5,000 a trade, delivery fees 0.541% + slippage 0.10% a round trip. Gate as in N1-N6 plus profit
in at least 6 calendar years. **None passed**; each earned a small gross edge that the costs more than took:

| rule | trades | gross | net | net t | halves | years > 0 | excess over the median stock (t) |
|---|---|---|---|---|---|---|---|
| G1 gap up 3-15% on 2x volume, strong close above MA50, hold 10 | 913 | +0.28% | -0.36% | -1.7 | -0.58 / -0.63 | 5 of 10 | +0.02% (0.1) |
| G2 gap down 3-12% rejected in an MA200 uptrend, hold 5 | 642 | +0.17% | -0.47% | -2.2 | -0.41 / -0.86 | 3 of 9 | +0.16% (0.8) |
| G3 gap up unfilled for 3 sessions, enter D+4, hold 10 | 1,114 | +0.49% | -0.15% | -0.7 | -0.22 / -0.20 | 4 of 10 | +0.59% (2.1) |
| G4 gap to a 252-session closing high, hold 20 | 1,452 | +0.42% | -0.23% | +0.3 | +0.47 / -0.23 | 4 of 10 | -0.17% (1.1) |

On the recent market alone (from 2024-11-20) none passes either. G3 is the closest: it beats a random entry (excess +0.59%, t 2.1)
but its gross edge is below the round-trip cost, and a smaller cost is not a second chance (no variant is re-run). The earlier
tests of the intraday rule (8 years, 1,815 trades, net -0.06% at the old costs; weak-gap days, break-even stop, breadth,
bigger gaps first all no help) and these four leave no gap rule to put in the account.

**Decision: the account is removed** (the owner's instruction after the research above). Gone from the code: the engine in the
launcher, `gapgo_db_url` and `GAPGO_DATABASE_URL`, `GAPGO_VERSION`, the `/gapgo` and `/gapgo_history` Telegram commands, its
sections in `paper_report.py`, `forward_test_report.py`, `reconcile_paper_replay.py`, `intraday_data_quality.py` and the watchdog, the
`gapgo` replay strategy, `find_gap_setup`, and its tests (`tests/test_gap_and_go.py` became `tests/test_gap_only.py`, which keeps every
gap-only test). Kept: `first_gap_breakout`, the entry test, because the record-only S7 test still uses it, and this history. The
swing, ORB, gap-only, news and broker-calls accounts are unchanged. Gap-only (gaponly-v4) is no longer a control for anything; it
stays as its own experiment. Wherever the bots run, a `gapgo.db` left on disk is now unread and can be deleted by hand; the copy
on this PC (18 October, 3 trades) is in `Documents/trading-bot-final-backup/old-local-dbs/`. The 37 live trades were not
analysed: their database was not available here.

## The account's real brokerage plan, and what it changes (2026-11-11)

**The plan.** The owner's Angel One account is on a percentage plan: **0.03% of the order value intraday and 0.3% on delivery**,
NSE and BSE, with no minimum and no cap. Confirmed twice on 2026-11-11: by the owner from the app, and by Angel One's own
calculator (SmartAPI `estimateCharges`, logged in as the account), whose amounts `src/engine/costs.py` now reproduces to the paisa
(tests pin them). It is not the public "lower of Rs 20 or 0.1%, minimum Rs 5" plan of the pricing page.

| Round trip, fees only | Was modelled | Real |
|---|---|---|
| Intraday, any size | 0.271% at Rs 5,000 (the 2026-11-06 "correction", wrong for this account) | **0.106%** |
| Delivery, Rs 2,200 | 0.95% (zero brokerage, DP charge Rs 15.93) | **2.00%** (0.93% + the Rs 23.60 DP charge on the sale) |
| Delivery, Rs 10,000 | 0.38% | **1.17%** |

**Intraday.** With 0.10% slippage a round trip costs 0.21%, the figure every test before 2026-11-06 used, so those results stand
and the 0.37% quoted from 2026-11-06 to 2026-11-11 was wrong. The record-only tests (S1, S5, S7) never left 0.21%. The paper
accounts booked the wrong schedule on 2026-11-06, 09 and 11 (about 0.17% too much a round trip); the booked rows are left as they
are, and `scripts/forward_test_report.py` now costs every trade from its fill prices at today's schedule, so no verdict mixes
schedules. N1-N6 were run again on the 8 years at the real costs: N1 -0.26%, N2 -0.27%, N3 -0.22%, N4 -0.09%, N5 -0.03% (t -0.4),
N6 -0.21% net a trade; none passes, on the full period or the recent market.

**Swing.** This is the finding that matters: every swing backtest and the paper account charged less than half the real cost.
The gap rules G1-G4 (2026-11-09) were costed at 0.54% + slippage on Rs 5,000; the real figure is 1.40% + slippage, so they fail by
more. The live configuration re-run at the real costs is in the next section.

**Also fixed the same day.** (1) The "09:30 step started late" alert fired after every restart; a step that started in time is now
noted in the account's database (`control_flags`, `step_in_time`) and a later restart stays quiet. (2) The forward-test report
shows the swing account's profit next to the same money put into the Nifty 50 on the same days (on 2026-11-11: account
Rs -836, index Rs +2,398). (3) A half-finished merge with the 2026-11-09 commit that removed gap-and-go had left two version
lines and the removed account's row in the launcher; resolved, gap-and-go stays removed.

## Monthly ETF rotation: pre-declared test FAILED (2026-11-11, R1-R2)

Idea: with delivery brokerage at 0.3% a side, a rule that trades a few large positions a few times a year pays far less in costs
than fifteen small stock positions. `scripts/research_etf_rotation.py` (rules and gate in its docstring before any result): each
month end rank NIFTYBEES, JUNIORBEES and GOLDBEES by 12-month return, hold the best one (R1) or the best two (R2), cash for one
that does not beat cash; Rs 25,000, the account's delivery fees, 0.05% slippage. Angel One daily bars 2010-01-04 to 2026-11-09
(already split-adjusted), reported from 2011.

| | Full: CAGR / Sharpe / worst drawdown | 1st half | 2nd half | CAGR at twice the costs |
|---|---|---|---|---|
| R1 best one | +9.5% / 0.58 / -52.1% | +10.5% / 0.71 / -22.7% | +8.5% / 0.50 / -52.1% | +7.2% |
| R2 best two | +9.1% / 0.74 / -21.6% | +9.0% / 0.80 / -15.9% | +9.1% / 0.70 / -20.3% | +7.8% |
| NIFTYBEES bought and held | +10.3% / 0.73 / -36.3% | +7.9% / 0.60 / -24.8% | +12.7% / 0.86 / -36.3% | +10.3% |

**Neither passed** (the gate needed more return, a higher Sharpe and a shallower drawdown than the benchmark in both halves). R2
did what trend rules usually do, a much shallower drawdown for a lower return, and lost to the index in the second half. No
account is added and no variant is re-run. What it shows for the owner's goal: on this account's costs, holding the index ETF
(about 10% a year here, one purchase) is the bar, and nothing tested in this project has cleared it.

## Swing at the real delivery costs: the core sleeve passes, the stock picks cost 2% a round trip (2026-11-11)

`scripts/research_swing_costs.py` (both questions and their gates declared in its docstring before the results), the live
configuration on 2,601 NSE stocks, 2017-10 to 2026-10, today's listings (survivorship bias lifts every row alike).

**The live configuration costed properly.** At the old zero-brokerage costs it returned +349% (Sharpe 0.93, drawdown -44.7%,
2026-10-23). At the real plan: **+235%, CAGR 14.7%, Sharpe 0.78, drawdown -49.4%, 329 trades, fees 62% of the starting capital**
over nine years. The bias in this number is about 9 points a year (section 1), so after it the stock picks are not shown to
beat the index, which is what the live month says too (account Rs -836, the same money in the Nifty 50 Rs +2,398).

**Core sleeve (`blend`), the 2026-10-26 test and gate repeated word for word at the real costs: PASSED.**

| Core weight | Full: return / Sharpe / maxDD | Last 3y: return / Sharpe / maxDD |
|---|---|---|
| 0% | +226% / 0.76 / -49.4% | +48% / 0.70 / -34.8% |
| 25% (live) | +214% / 0.82 / -44.2% | +47% / 0.77 / -29.5% |
| 40% | +204% / 0.84 / -41.5% | +46% / 0.82 / -26.2% |
| 50% | +197% / 0.85 / -39.6% | +45% / 0.84 / -24.4% |
| 60% | +189% / 0.86 / -37.8% | +44% / 0.87 / -23.2% |
| 100% | +151% / 0.77 / -34.3% | +37% / 0.85 / -20.5% |

25%, 40%, 50% and 60% all pass (Sharpe at least 0.05 higher, drawdown no worse, return within a quarter, in both windows, with
passing neighbours). The rule fixed beforehand takes the smallest: **25%, the sleeve the account already holds**
(`CORE_SLEEVE=NIFTYBEES:0.10,MID150BEES:0.15`). Nothing changes in the account; the sleeve is no longer only a risk preference.
The trend across the table (more index, higher Sharpe, shallower drawdown, a little less of a biased return) is the honest
direction of travel if the stock picks still lag the index when their forward test ends.

**Position count at the real costs: none passed, the live count stays.** n positions of 0.90/n each against the live 15 x 8.8%:

| Setup | Full: return / Sharpe / maxDD / fees of capital | Last 3y: return / Sharpe / maxDD |
|---|---|---|
| base (live) | +235% / 0.78 / -49.4% / 62% | +90% / 1.05 / -38.0% |
| 4 x 22.5% | +299% / 0.76 / -50.1% / 53% | +232% / 1.58 / -40.2% |
| 5 x 18% | +179% / 0.63 / -54.4% / 40% | +238% / 1.66 / -38.6% |
| 6 x 15% | +228% / 0.73 / -52.2% / 41% | +161% / 1.36 / -32.5% |
| 8 x 11.2% | +178% / 0.67 / -52.5% / 47% | +130% / 1.28 / -33.1% |
| 10 x 9% | +189% / 0.71 / -52.1% / 50% | +93% / 1.10 / -34.3% |
| 12 x 7.5% | +272% / 0.85 / -46.7% / 59% | +122% / 1.30 / -31.6% |

Fewer, larger positions looked far better in the last three years and worse over the full period: no ordering holds in both
windows, the same path noise as on 2026-10-23. Only 12 x 7.5% beats the base's Sharpe and drawdown in both windows, and its
neighbour 10 x 9% does not, so it is not a plateau. Larger positions do not rescue the costs either: fees still take 40-59% of the
starting capital. The swing parameters stay; swing-v6 and its forward test are untouched.

## ORB entries after midday: pre-declared test FAILED, the 14:00 limit stays (2026-11-12)

The owner asked why orb-v6 still buys after 12:00, with little of the session left. One hypothesis, declared in
`scripts/research_orb_entry_time.py` before it ran: move the last entry from 14:00 to 12:00 only if entries from 12:00 lose
money, lose more than the earlier ones on the same dates (t <= -2.0), in both halves and from 2024-11-20. Data: the 8-year
Angel One 5-minute cache, 200 stocks, 148,432 orb-v6 signals on 2,182 dates, every signal taken, costs 0.206% a round trip.

| signal bar | trades | gross | net | stopped |
|---|---|---|---|---|
| 09:20-09:55 | 52,097 | -0.092% | -0.357% | 37% |
| 10:00-10:55 | 40,937 | +0.003% | -0.267% | 28% |
| 11:00-11:55 | 24,684 | +0.017% | -0.255% | 23% |
| 12:00-12:55 | 17,460 | +0.013% | -0.235% | 18% |
| 13:00-13:55 | 13,254 | +0.057% | -0.217% | 13% |

The opposite of the hypothesis: late entries lose less than early ones (+0.069% a date, t +5.0; both halves; level from
2024-11-20, -0.005%, t -0.2). The limit stays at 14:00 and orb-v6 is unchanged. The table is not a reason to trade later
either: every hour loses after costs, and before costs no hour earns more than 0.06% against a cost of 0.21%. The live
5-position limit and stock list are not in this test. Log: `logs/research_orb_entry_time.log`.

## orb-v7: leaders in a rising market, strongest first (2026-11-12; the owner's decision; NOT proven)

The owner asked for a rule built on judgement about the present market instead of another pass or fail on old data. The
reasoning: a close above the 09:15 bar's high is bought by every screen and algorithm, so by itself it carries no information
(gross -0.02% a trade over 8 years, above). It can only mean something when money is really moving into the stock and the market
is not pulling against it. orb-v6 also gave its five positions to the first five signals in the stock list's order, which is
chance, not choice.

Rule, from the restart after the close of 2026-11-12 (`strategy.orb_leaders`, `strategy.day_gains`, the engine's `priority_fn`):
- the orb-v6 signal, stop and exit, unchanged (first close above the 09:15 bar's high, 09:20-14:00, above VWAP, 1.5x volume; stop
  at that bar's low; out at 15:15);
- bought only when at least 60% of the scanned stocks are above their previous close (a rising market);
- bought only when the stock itself is up at least 2% on its previous close (a leader);
- one scan's signals are tried strongest first (largest gain on the day);
- every other signal is still recorded, as SKIPPED with its reason, so S1 keeps its full record (`scripts/shadow_report.py` now
  reads orb-v4, orb-v6 and orb-v7 signals).
If under half the scanned stocks have a previous close, the market cannot be measured and nothing is bought that scan.

What the data says about it (a check made while choosing, not a pre-declared test, so not evidence): on the 8-year Angel One
bars the signals that meet both conditions lose -0.13% a trade against -0.23% for all signals and -0.35% for the first five a day
in list order; in 2026, -0.09% (2,110 signals) against -0.22%. A replay of 2026-10-28 to 2026-11-11 (10 sessions, far too few):
orb-v7 30 trades +2.6%, orb-v6 67 trades +7.2%. So the judgement is that it loses less and trades less; nothing shows a profit
yet. The forward test restarts from 2026-11-13 against -0.09% a trade. The replay tool follows it: `--strategy orb` is orb-v7,
`orb6` the rule before.

## The market details the bot already has now decide entries (2026-11-12; the owner's decision; NOT proven)

Until now the market's state (the regime, today's breadth) was written next to each intraday entry and changed no decision, and
the intraday accounts knew nothing about industry groups. The owner asked for both to be used before a stock is selected.

- **Sectors** (`src/data/sectors.py`): Yahoo Finance's eleven sectors, one request a stock, kept in
  `research_cache/sectors.json` and looked up in the background for stocks the cache lacks; a stock without one has no sector
  check. (NSE's finer industry list is not used: NSE's terms forbid automated downloads.) A sector's gain on the day is the
  median of its scanned stocks (`strategy.sector_gains`, at least 3 stocks).
- **orb-v7** (above) also refuses a breakout in a stock whose group is down on the day. On the 8-year bars (with NSE's industry groups, read once by hand for
  the check) 97% of orb-v7's signals already had a rising group, so this changes little there.
- **gaponly-v6**: no entry while under 40% of the scanned stocks are above their previous close (the regime's own WEAK line),
  nor in a stock whose group is down on the day. In the account's own record, entries on WEAK days lost -0.86% a trade (20
  trades, 5 days, -Rs 758) against -0.19% on STRONG days (23 trades): seen in 10 days, so a reason, not evidence.
- **calls-v3**: a broker call is not followed while the regime's live breadth is under 40%. Its entries carried no market tag,
  so there is no record to look at; the reason is only that a long against a falling market starts behind.
- **news-v5 is unchanged**: it is the one account in profit, 10 of its 11 trades were on STRONG days anyway, and its reason to
  buy is the filing. **swing-v6 is unchanged**: its AI already reads the market context and the hot groups (`MarketPulse`).
Refused signals are recorded as SKIPPED with the reason. Forward tests of orb-v7, gaponly-v6 and calls-v3 start 2026-11-13.

**Fix, 2026-11-13 (first live day; no version change).** The market and sector counts of ORB and gap-only were taken over the
stocks still being scanned, and a scan leaves out every stock already bought or skipped that day: mostly the risers. So the
market read weaker as the day went on (at 12:00 on 13 Nov ORB saw 15% up while all 500 stocks showed 34%). The counts now
use every stock in the list; only the scanning is limited to the remaining ones (`IntradayEngine._scan`). This is what the
rule described from the start (and what the 8-year check while choosing it measured), and no orb-v7 or gaponly-v6 trade
was made before the fix, so the versions and the forward-test start stand. The replay tool runs the same engine, so it is fixed too.

## Swing position size: rounding to the nearest share (swing-v7, 2026-11-13; the owner's point)

The owner found the swing positions too small to earn much from a winner. They were smaller than intended: the target is 8.8%
of equity (about Rs 2,150) but the 17 closed trades averaged Rs 1,339 (Rs 657 to Rs 2,175), because the risk engine always
rounded whole shares down (a Rs 1,480 share on a Rs 2,150 target was one share) and late buys took the leftover cash.

The 10-year live-configuration backtest at the real 0.3% delivery plan (`logs/research_swing_sizes.log`, `..._sizes2.log`; the
same harness and data as 2026-11-11), the rounding change in every row:

| setup | full: return / Sharpe / maxDD / fees | last 3 years: return / Sharpe / maxDD |
|---|---|---|
| live before (15 x 8.8%, rounded down; 2026-11-11 run) | +235% / 0.78 / -49.4% / 62% | +90% / 1.05 / -38.0% |
| **15 x 8.8%, rounded to nearest (adopted)** | **+281% / 0.85 / -50.0% / 59%** | **+133% / 1.34 / -29.2%** |
| 15 x 8.8%, nearest, no buy with fees over 2.5% | +252% / 0.79 / -40.5% / 55% | +109% / 1.18 / -36.8% |
| 8 x 10.8% (2 ETFs + 6 stocks), 2.5% floor | +220% / 0.73 / -49.9% / 45% | +105% / 1.13 / -36.1% |
| 6 stocks x 14.4%, 2.5% floor | +210% / 0.69 / -53.6% / 40% | +160% / 1.37 / -32.5% |

Adopted: rounding to the share count nearest the target, at most 25% over it and never past the cash or exposure limits
(`risk_engine.ROUND_UP_LIMIT`); better in both windows on return and Sharpe, drawdown about the same. Not adopted: fewer, larger
positions (less in fees, but worse over the full period: fewer stocks miss more of the rare big winners) and the 2.5% fee floor
(worse in both windows). The rounding is a sizing mechanic, not a new signal, and the result is one backtest on today's listings,
so it is NOT proven. The settings (15 positions, 8.8%, 4% fee cap) are unchanged. Forward test of swing-v7 from 2026-11-16.

## orb-v8: the whole market's movers join the breakout scan (2026-11-16; the owner's decision; NOT tested)

The owner's point: the fixed 500-stock list is not where the day's opportunities are. On 16 Nov at 10:30 (Angel One quotes
of all 2,748 NSE equities that traded), 45 liquid stocks outside the list were up 2% or more (Rs 5 crore or more traded),
against 25 inside it; the list and the whole market were equally weak (30% and 32% of stocks up).

- `src/data/in_play.py` quotes every NSE equity every 5 minutes from 09:20 to 14:00 (about 60 requests, about 50 seconds) and
  adds to the breakout scan the stocks up at least 2% with at least Rs 5 crore traded, priced at Rs 50 or more and not within
  1% of the upper circuit, the most traded first, at most 100 a day. The stream subscribes them mid-session and fetches their
  earlier bars, so the rule (09:15 bar range, volume, leader, sector) applies to them unchanged. Trade-to-trade stocks are
  still refused at entry.
- The market check (60% of stocks up) and the sector check now read all NSE stocks from the same scan; while the scan is
  older than 15 minutes they read the list's own bars, leaving out the added stocks (chosen for rising). Broker calls'
  40% check reads the same whole-market figure.
- The market check stays. Checked on the 8-year bars before the change (200 stocks, every orb-v6 signal in a stock up 2% or
  more): -0.14% a trade on days with 60% or more of stocks up (20,901 trades), -0.24% at 40-60%, -0.47% under 40% (2,235),
  -0.68% under 40% for stocks up 4% or more. A breakout on a falling day lost the most, so falling days stay skipped.
- No test of the added stocks is possible: the 8-year 5-minute cache holds only 200 large stocks. The forward test of orb-v8
  starts 2026-11-16; its expected value is orb-v7's.

## Swing exits at the real fees (2026-11-16; `scripts/research_swing_exits.py`; the owner's question): none passed

The owner asked why holdings well up (CUPID +46% at best, CHENNPETRO +6% then -4%) are not sold. The live exits are a 15% stop
below the entry, a close under the 200-day average and a +100% target. Rerun of the 26 Oct test at the 0.3% plan, tighter
trails and profit targets added, gate unchanged. 10 years (2017-10-31 to 2026-10-22) / last 3 years:

| exit | return | Sharpe | worst drop | last 3y return | last 3y Sharpe |
|---|---|---|---|---|---|
| live (15% stop, MA200, +100% target) | +281% | 0.85 | -50% | +133% | 1.34 |
| trail 10% / 15% / 20% / 25% / 30% below the high | -72% / +132% / +127% / +87% / +72% | -1.41 to 0.57 | -53% to -73% | -42% to +51% | -0.73 to 0.72 |
| stop to entry after +10% / +20% | +63% / +78% | 0.37 / 0.42 | -64% / -54% | +81% / +34% | 0.99 / 0.53 |
| sell at +20% / +30% / +50% | +29% / +146% / +125% | 0.25 / 0.60 / 0.55 | -59% / -49% / -56% | -7% / +8% / +69% | 0.00 / 0.24 / 0.91 |

Why: 32% of the live rule's trades win, and a few large winners carry it (average +6.8% a trade). Any earlier sale cuts those
winners on an ordinary pull-back, and each extra sale pays about 0.9% plus Rs 23.60 to switch. The exits stay as they are.
On 16 Nov the 15 holdings were Rs 2,329 up on Rs 19,875 invested and had given back Rs 340 from their best closes.

## Swing: book half the profit at a target (2026-11-16; `scripts/research_swing_partial.py`): none passed

The owner's question: profits come and go while a winner is held. Pre-declared before any result: sell half the shares once the
high reaches +20% / +30% / +50% (`simulate(partial_at=...)`), the rest on the live exits; the 16 Nov exit gate word for word.

| Rule | Full: return | Sharpe | Worst | Last 3y: return | Sharpe | Worst |
|---|---|---|---|---|---|---|
| Live exits | +281% | 0.85 | -50.0% | +133% | 1.34 | -29.2% |
| Half at +20% | +185% | 0.71 | -46.7% | +78% | 1.03 | -37.0% |
| Half at +30% | +204% | 0.75 | -55.5% | +90% | 1.10 | -36.5% |
| Half at +50% | +322% | 0.91 | -50.1% | +59% | 0.82 | -40.6% |

Booking half wins more often (45-57% of trades against 32%) but earns less in the last three years in every row, with deeper falls;
half at +50% is better over the full period only, from its first years. The live exits stay.

## orb-v9: the market line matched to the whole-market count (2026-11-17; `scripts/research_breadth_calibration.py`)

orb-v8 counts every NSE stock for the "market rising" check but kept the 60% line set on the ~200 tested stocks. Declared before
any number: daily close-to-close breadth over the last 3 years from Angel One daily bars; the whole-market line that lets through
the same share of days as 60% on the tested set replaces 60% if it differs by 5 points or more.

| Stocks up on the day | Median | Days at 60%+ |
|---|---|---|
| Tested set (201) | 51% | 35% |
| Live list (500) | 50% | 31% |
| Whole market (2,985) | 48% | 27% |

The matched line is 54.7%, so 55% (days classified alike with the tested set: 86%, against 85% at 60%). From 2026-11-17 the
breakout account needs 55% of all NSE stocks up, and 60% when only the list can be read. 16 Nov itself was refused either way
(whole market 30%, tested set 40%). The gap-only (list count, 40%) and broker-calls (40%) lines were not part of this test.

## A short-term (2-20 session) delivery account: seven candidates, none passed (2026-11-16; ST1-ST7)

Pre-declared in `scripts/research_short_term.py` before the data was downloaded. Angel One daily bars, 2,398 NSE stocks with 300+
sessions, Nov 2016 to Nov 2026; judged at Rs 10,000 a trade, where a round trip costs 1.17% in fees plus 0.10% slippage.

| Rule | Trades | Gross | Net | t | Beats the median stock by | Years profitable |
|---|---|---|---|---|---|---|
| ST1 RSI(2) dip in an uptrend | 31,074 | +0.62% | -0.65% | -12.7 | +0.72% (t 12.6) | 1/10 |
| ST2 three-day sell-off in a strong trend | 20,652 | +0.77% | -0.50% | -10.3 | +0.79% (t 11.6) | 2/10 |
| ST3 momentum leader back at its 20-day average | 9,090 | +0.54% | -0.73% | -5.5 | +0.35% (t 2.8) | 4/10 |
| ST4 NR7 inside-day breakout | 15,574 | -0.13% | -1.40% | -22.5 | -0.32% | 0/10 |
| ST5 weekly momentum top 10 | 4,800 | +0.27% | -0.99% | -4.6 | +0.32% (t 2.0) | 2/10 |
| ST6 weekly reversal, 10 biggest losers | 4,800 | +0.57% | -0.70% | -3.8 | +0.62% (t 6.1) | 0/10 |
| ST7 20-day breakout without a gap | 17,928 | +0.25% | -1.02% | -7.2 | +0.24% (t 0.3) | 3/10 |

Every rule loses after costs, in both halves and from Nov 2024 alone; at Rs 25,000 a trade too (ST2 best, -0.36%). The dip rules
(ST1, ST2, ST6) do find a real edge over the average stock, +0.6% to +0.8% a trade, but a delivery round trip on this account's
plan (0.3% brokerage a side, STT 0.1% a side, Rs 23.60 DP) costs about twice that. No short-term delivery account is opened.
Not re-run with other thresholds; a new idea is a new test.

## Swing: skip a buy already up a lot over the last month (2026-11-18; `scripts/research_swing_runup.py`; the owner's question): none passed
Owner's idea: a stock already up a lot in the past month still looks strong to the scanner but may fall back. Tested on Angel One
daily bars (2,398 NSE stocks, 2017-11 to 2026-11, live configuration and real fees): drop a candidate whose close is more than X
above its close 21 sessions earlier, before the top-N cut. Gate as for the exit tests (pre-declared). Log `logs/research_swing_runup.log`.

| Skip if 1-month gain above | Full: return, Sharpe, maxDD | Last 3y: return, Sharpe, maxDD |
|---|---|---|
| none (live) | +99%, 0.48, -53.6% | +178%, 1.57, -33.6% |
| 10% | +309%, 0.89, -38.9% | +49%, 0.70, -46.3% |
| 15% | +159%, 0.62, -49.7% | +74%, 0.90, -30.1% |
| 20% | +233%, 0.76, -51.8% | +59%, 0.78, -35.7% |
| 25% | +199%, 0.71, -48.1% | +46%, 0.66, -33.4% |
| 30% | +222%, 0.74, -50.9% | +90%, 1.04, -33.9% |

All fail: every variant beats the live rule over 9 years but loses badly over the last 3. The live rule's own trades split by the
1-month gain before the buy show no "already up, so it falls" pattern: full period up to 10% +7.1% (217), 10-20% -6.4% (66),
20-30% +3.7% (20), over 30% +8.3% (20); last 3 years +11.3% (64), +0.2% (20), -7.1% (13), +34.8% (5). The big run-ups did best;
the differences between rows come from which other stocks fill the freed slots, not from avoiding losers. RSI(14) < 70 stays the
only stretch filter.

## Short-term account, round 2: seven more candidates, none passed (2026-11-18; SU1-SU7; `scripts/research_short_term2.py`)
Owner asked for more research after ST1-ST7. Round 2 aimed at bigger moves (market washouts, turn of the month, upper-limit closes,
quiet pull-backs, leaders in weak markets, first 52-week highs after a base, 4-week risk-adjusted momentum); same data, costs,
control and gate as round 1. Log `logs/research_short_term2.log`.

| Rule | Trades | Gross | Net | t | Excess (t) | Years + |
|---|---|---|---|---|---|---|
| SU1 washout rebound | 173 | +3.47% | +2.21% | 0.5 | -0.33% (-1.7) | 3/4 |
| SU2 turn of month | 2,220 | +0.61% | -0.66% | -2.3 | +0.10% (0.5) | 2/10 |
| SU3 upper-limit close | 536 | -0.37% | -1.63% | -2.8 | -0.43% | 1/7 |
| SU4 quiet pull-back | 1,893 | -0.04% | -1.31% | -4.0 | -0.07% | 2/9 |
| SU5 leaders, weak market | 770 | -0.52% | -1.79% | -3.2 | -0.80% | 1/8 |
| SU6 first 52-week high | 1,428 | +1.85% | +0.58% | 1.0 | +1.48% (2.9) | 5/10 |
| SU7 4-week momentum | 815 | +2.52% | +1.26% | 1.5 | +2.18% (3.1) | 8/10 |

All fail. The two that clear costs on average are both momentum held 4-6 weeks (SU6, SU7): their edge over the median stock is
real (t about 3), but the date-clustered t of the net is only 1.0-1.5 because their trades bunch on few dates and move with the
market. The lesson of both rounds: in this account's delivery costs, only effects held about a month or more are large enough;
that is the swing account's own momentum effect on a shorter clock. Nothing re-run with other thresholds.

## Short-term round 3: SU7 with profit-target exits (2026-11-19; SV1-SV4; `scripts/research_short_term3.py`; the owner's idea): none passed
Same entries as SU7; exit at a profit target or a stop, at most 60 sessions. Log `logs/research_short_term3.log`.

| Exit | Trades | Net | t | Excess (t) | Years + | From Nov 2024 |
|---|---|---|---|---|---|---|
| SU7: 20 sessions | 815 | +1.26% | 1.5 | +2.18% (3.1) | 8/10 | +1.57% |
| SV1 +8% / stop 8% | 1,044 | -0.47% | -1.3 | +0.45% | 4/10 | -0.52% |
| SV2 +10% / stop 8% | 1,027 | -0.30% | -0.6 | +0.47% | 5/10 | -0.49% |
| SV3 +15% / stop 10% | 954 | +0.64% | 1.2 | +1.09% (2.6) | 7/10 | +0.01% |
| SV4 +20% / stop 10% | 911 | +1.28% | 1.8 | +1.49% (2.9) | 7/10 | -0.07% |

Small targets cut the winners that pay for the losers (as with the swing targets); +20% only matches the 20-session hold over 10
years and is worse in the recent market. The time exit stays the better of the two for these entries.

## Swing: also buy stocks turning up from a downtrend (2026-11-23; `scripts/research_swing_turn.py`; the owner's question after OIL): none passed
Turner: every live filter but the trend test; price just back above a rising 50-day average (under it within 10 sessions) while
price or the 50-day is still under the 200-day. Turners are sold on a close under the 50-day until they regain the 200-day
(backtest `turn_exit_ma`). Angel One daily, 2,398 NSE stocks, live configuration and fees. Log `logs/research_swing_turn.log`.

| Variant | Full: return, Sharpe, maxDD (turner trades, their avg) | Last 3y: return, Sharpe, maxDD (turner trades, avg) |
|---|---|---|
| live | +99%, 0.48, -53.6% | +178%, 1.57, -33.6% |
| TR1 ranked together | +212%, 0.72, -51.7% (5, -5.6%) | +68%, 0.86, -36.3% (1, -9.9%) |
| TR2 up to 3 a day first | +0%, 0.10, -64.0% (414, -0.7%) | +9%, 0.25, -35.5% (223, -2.1%) |
| TR3 empty slots only | same as live (0 turners) | same as live (0) |

All fail. When turners are actually bought (TR2) they lose on average and crowd out the uptrend leaders; ranked with the live
list they almost never qualify (weak 12-1 momentum), and there are always enough live candidates to fill the slots. The
uptrend rule stays.

## Broker house calls scored on Angel One bars, against the Nifty (2026-12-08; first look, not a verdict)
230 calls first read while still open (Oct 14 - Dec 8, `house_calls.db`), 182 resolved and scored on the intraday engine's saved
Angel One 5-minute bars (`intraday.db` angel_bars; 29 published before those bars start and 6 without bars are left out).
Entry at the first bar after publication, exit at the call's stop, target, the broker's BOOK PROFIT or its time limit (the
rules of `src/data/house_call_score.py`). Costs: 0.21% for Intraday, the real delivery round trip (1.27% at Rs 10,000) for the
others. Market: the Nifty 50 (Angel One 5-minute index bars) over the same entry-to-exit span.

| Kind | n | Gross | Net | Nifty same span | Excess over the Nifty (t) |
|---|---|---|---|---|---|
| BTST buy | 33 | +0.50% | -0.77% | +0.43% | +0.06% (0.2) |
| Intraday buy | 56 | -0.02% | -0.23% | -0.03% | +0.00% (0.0) |
| Intraday sell | 28 | +0.09% | -0.12% | -0.14% | +0.23% (1.4) |
| Momentum buy | 19 | +1.14% | -0.13% | +1.02% | +0.11% (0.1) |
| Stellar Pick buy | 14 | +0.32% | -0.95% | +1.60% | -1.28% (-1.3) |
| Swing Trade buy | 32 | +1.42% | +0.16% | +1.17% | +0.25% (0.4) |

No kind shows an edge over the market: what the swing-type calls made is what the Nifty made while they were held, and after
delivery costs every kind but Swing Trade (+0.16%, t 0.2) loses. Six weeks of a rising market, 14-56 calls a kind: a first look.
Note: `scripts/score_house_calls.py` reads only one month of Yahoo bars, so a call older than that is entered at the first bar
Yahoo still has, not at publication, and it charges the intraday cost on delivery calls; this table replaces its numbers.

## Intraday entries near the 52-week high (2026-12-08; `scripts/research_range52w.py`; lead from the live accounts): none passed
Live: ORB trades in the lower half of their 52-week range lost -0.77% (28), at 80-95% made +1.63% (12); gap-only had the same
order. On the 8-year Angel One 5-minute bars (200 stocks, 2018-10 to 2026-11, every signal taken, 0.21% costs) there is no such
order. Mean net a trade by position in the 252-session range (< 0.5 / 0.5-0.8 / 0.8-0.95 / >= 0.95):
ORB (131,524) -0.20% / -0.23% / -0.23% / -0.24%; ORB leaders on a 60% tape (18,977) -0.15% / -0.17% / -0.13% / -0.02%;
gap-only (7,639) -0.18% / -0.09% / -0.28% / -0.22%. The pre-declared top-fifth cut fails on every set (its own mean below zero,
t -4.6 to -21.5; top minus rest -0.03% to +0.07%). The live split was chance; no filter is added.

## Data and robustness fixes (2026-12-08)
- Live 5-minute bars (src/data/angel.py BarBuilder): ticks are last-price snapshots, so bars missed their extremes; the live 09:15
  bar of AFCONS, IGIL, HEGAM and DABUR was 0.1-0.3% under the exchange candle and the breakout fired early (the forward report's
  "entries whose signal is gone on the final bars", 5 of 48). A bar now takes the day's new high or low reached while it forms,
  and the 09:15 bar the day's open. Rule unchanged; the bars now match the candles the research uses.
- An in-play stock (added mid-session) is judged only once its Angel One bars are in, not on Yahoo's for the first step.
- The broker-calls account records the market context with each signal and refuses trade-to-trade stocks (as the others).
- A rejected OpenRouter key warns at startup instead of stopping the swing bot; analyses fall back to HOLD meanwhile.
- Gap-only and broker calls' 40% market line checked against the whole-market count (`research_breadth_calibration.py
  --line 0.40`): the matched line is 37%, within the 5-point margin, so 40% stays.

## Swing stop sized to the stock's ATR (2026-12-08; `scripts/research_swing_atr_stop.py`): none passed, the 15% stop stays
Stop = 2.5 / 3 / 4 x the 14-day ATR (held within 8-25%), all else live, Angel One daily bars of every NSE stock.
Full 2017-11..2026-11 (return / Sharpe / maxDD): base +99% / 0.48 / -53.6%; ATR2.5 +51% / 0.33 / -56.4%; ATR3 +97% / 0.47 / -55.0%;
ATR4 +215% / 0.73 / -47.7%. Last 3 years: base +178% / 1.57 / -33.6%; ATR2.5 +115% / 1.22; ATR3 +91% / 1.02 / -40.2%;
ATR4 +89% / 1.05 / -37.0%. ATR4's full-period lead is all in 2017-2023 and reverses in the recent market; no variant beats
the base in both windows, so nothing changes.

## The swing AI reviewed, and swing-v8 (2026-12-08, the owner's decision)
How the AI was used to swing-v7 (src/agents/technical): for every candidate and holding, once a bar, an analyst call shown the
chart numbers the rule had already used, the rule's verdict, 12-1 momentum, Yahoo company data, the Nifty/VIX/crude line, any
broker call and the sector pulse; then a veto-only critic. Its answer (BUY/HOLD/SELL, confidence >= 0.60) decided buys; sizing
was flat. Findings on 25 Sep - 7 Dec (one row per stock and bar):
- It followed the rule on 503 of 524 rule BUYs of new stocks; it blocked 21 (4%), 19 of them through the critic, 20 under
  nemotron-3-ultra (the model since 23 Nov). It added 14 stocks only a broker call had listed. Too few to judge (S2: 9 of 100).
- Its company data was wrong for about 15% of stocks (Yahoo: negative quarterly sales, 0% promoter holding, missing quarters),
  and blocks rested on it (HINDOILEXP four days running on "sales -60%", from a -Rs 206 crore quarter).
- Asked the same prompt three more times, the analyst said BUY 3/3 on two of the three blocked stocks; HINDOILEXP and SGMART
  flipped between answers.
- Published work finds a language model useful on fresh company news (next-day returns, small stocks, bad news: Lopez-Lira and
  Tang), not on multi-month stock selection under bias controls (FINSABER, arXiv 2505.07078). Our news account reads filings.

swing-v8 (src/agents/filings): the price rule decides (the backtests' system). A rule BUY with no filing or broker call in 30
days is bought without asking. Otherwise the AI reads them (filings as the news watcher stored and labelled them; it now also
keeps the swing candidates' filings) and may answer BLOCK only with a reason from a fixed list (fraud/governance, regulator,
promoter selling or pledge, a large profit fall, a broker SELL, a pending corporate event), citing an item and quoting it. The
block stands only if the quote is in the item and a second ask repeats the reason. No AI adds, no AI sells, no chart or Yahoo
numbers in the prompt; when the AI is down the rule's buys go ahead. The old AI's code was removed the same day (git history).

Pre-declared tests (src/research/shadow.py, in the daily test tracker), from the first swing-v8 bar (2026-12-09):
- S8: after 40 blocks, blocked stocks must trail the same bars' bought rule BUYs by >= 2% over 20 sessions (t >= 2 over the
  dates), or the block becomes an alert only.
- S9 (record only): after 100 good-news rule BUYs on 30 dates, they must beat the same bars' rule BUYs without good news by
  >= 2% over 20 sessions (t >= 2, both halves positive) before buying them first is proposed.

## Good-news footprint in price as a swing ranking (2026-12-08; `scripts/research_swing_news_jump.py`): FAIL
The good-news lead (11 stocks) cannot be backtested on filings (none before 2026-10-21), so its price footprint was: a day in
the last 20 with a 5% rise on 3x the median volume, those candidates bought first. Full 2017-2026: +210% / Sharpe 0.71 /
-43.8% against +99% / 0.48 / -53.6%; last 3 years: -11% / -0.03 / -47.5% against +178% / 1.57 / -33.6%. Fails the gate (the
recent market reverses it). The footprint was common (84 of 226 candidates a day lately), so it is not the same thing as a
filing read as good news; S9 tests that one forward.

## AI outage alert (2026-12-23; alerting only, no trading rule changed)
OpenRouter refused the key (401) from 2026-12-10 12:17 to 2026-12-16 10:32 IST, so rule BUYs went ahead without the filings check.
The alert logic would have sent one message, on 12-11, without a cause, and answers kept from earlier cycles hid the first day's
failures. Now only questions asked in the cycle count; the alert names the cause and what to do, returns on each day the outage
lasts, and is also written to logs/bot.log. A lone failure alerts when it repeats on the next cycle.

## Swing replacements on an untouched 2006-2016 holdout (2026-12-23; script removed 2026-12-25): FAIL
Three finalists from 2018-2026 (residual-momentum rank without the stop; the same with the stop and 12 slots; quarterly review) were
run once against the live rules. None beat live on CAGR in more than 35% of 40 market subsets in 2011-16 (70% needed), so swing-v8
stays. The live rules' median fall in 2006-11 was -66% (stock part only, without the ETF sleeve, exposure cap or drawdown pause).
Full report: docs/trading/swing-improvement-report-2026-12-23.md. That period is used: it cannot be an untouched holdout again.

## Swing: buy less, or wait, while the market is weak (2026-12-25; script removed the same day; the owner's question): none passed
Weak = the average share under its 200-session average. Median worst fall / CAGR, against buying as now:

| | 2006-11 (crash) | 2011-16 | 2017-22 | 2022-26 |
|---|---|---|---|---|
| now | -64.3% / 4.7% | -27.7% / 38.7% | -49.0% / 12.0% | -33.3% / 30.3% |
| half size while weak | -54.2% / 7.9% | -26.4% / 33.5% | -42.2% / 11.7% | -32.3% / 19.2% |
| wait until it turns up | -58.7% / 7.1% | -27.7% / 37.6% | -49.4% / 11.8% | -41.7% / 26.1% |

Both help in the crash (more than the same cut at the wrong dates does) and cost too much in 2022-26. The bot keeps buying as now.
Returns are inflated by today's listings; compare rows, not levels.

## Intraday: wrong previous close after a cut price stream (2026-12-29; data fix, no trading rule changed)
SmartApi's close handler raises with the installed websocket-client, so a dropped Angel One stream looked open and was never
reconnected: 7 of the 10 sessions from 12-15 to 12-28 ended early. The next morning "yesterday's close" was the last price before the cut.
Replayed at 09:30 on 500 stocks, wrong closes and gap-only signals, before and after the fix:

| Session | Wrong closes before | after | Gap signals before | after |
|---|---|---|---|---|
| 12-14 (feed whole the day before) | 0 | 0 | 8 | 8 |
| 12-18 | 390 | 0 | 50 | 12 |
| 12-23 | 267 | 0 | 6 | 4 |
| 12-24 | 269 | 0 | 10 | 5 |

At least 6 of gap-only's 9 entries from 12-21 to 12-24 were not gaps; 11 ORB and 2 news entries also used a wrong close. Now the stream is
reopened when it closes or is silent for two minutes, a bar cut in half is not saved, and a session with missing bars takes them from
the archive (or the stock from Yahoo). /market's breadth had the same fault. The intraday forward tests restart on 2026-12-30;
earlier trades are history only. Older results that used those mornings (12-16 to 12-29) should not be used as evidence.

## Broker-calls paper account removed (2026-12-29, the owner's decision)
`src/intraday/calls.py`, its /calls commands, reports and tests are gone. Final record on Rs 30,000: 37 closed trades (last 2026-12-10), 10
winners, net Rs -1,174 after Rs 398 of fees. `broker_calls.db` is kept as history. The broker's calls themselves (/research_start) stay:
swing reads them for candidates, its filings check and the house exit, and ORB notes them on its signals.

## News: fewer material filings since mid-November (2026-12-29)
Mostly the season: results were 93 to 96% of the material filings in the weeks of Oct 19 to Nov 2, and almost none are filed from
mid-November. Two faults added to it, and no trading rule was changed to fix them:
- 390 filings were never read (`FAILED`, mostly the December 9 to 16 AI outage) and never tried again. The watcher now reads them again
  when nothing newer waits: up to 3 tries, 6 hours apart after a failure, for filings of the last 30 days. Old news is not announced
  (unless swing holds the stock) and cannot be traded: the engine only acts on filings of the day's session.
- The best reader (nemotron-3-ultra) sometimes gets a 404 from its provider and was then dropped until the next restart, leaving the
  weaker nemotron-3.5-lightning (9 of 12 types and 9 of 13 numbers matching ultra's labels). It is now asked again after 30 minutes.
  dots-3-note is withdrawn from OpenRouter; nemotron-3.5-super-vl (10 of 12 and 8 of 13) replaces it as the last backup.
