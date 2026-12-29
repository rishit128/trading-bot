# Swing signal research · 23 December 2026

## Decision

Retain swing-v8 for the paper account. The 25% sector-strength ranking is the leading record-only candidate because it reduced historical drawdown in both normal-cost blocks. Its risk-adjusted return did not improve consistently. The account's exposure cap is binding, but the measured blocked buys underperformed the sampled older holdings. Lower turnover remains a credible improvement to test, and the live rank should continue to be assessed against competing scores. The current local history does not contain an untouched historical holdout for the variants previously explored.

## What the system actually trades

| Stage | Verified implementation |
|---|---|
| Discovery | The swing cycle includes current holdings, a liquid NSE scanner, sector-pulse names and eligible broker-research candidates. The standard scanner checks price, recent rupee turnover, volatility, stale data, price above the 50-day average, 50-day above the 200-day, and Wilder RSI below 70. The main ranking uses the price change from 252 to 21 sessions ago. The pulse route can admit a stock above its 50-day average without the standard moving-average stack, with its own RSI limit. |
| Decision | LangGraph runs candidate selection, market data snapshots and signal analysis, then orders portfolio decisions before execution. The quantitative rule sets direction. The filing agent can veto a qualifying BUY only with a cited reason from recorded filings or broker calls and confirmation on a second request. With no qualifying input or an unavailable model, mechanical buys can proceed. |
| Execution and sizing | Current paper orders use the risk engine, available cash, whole shares, headroom and fee checks. The existing reference account targets about ₹4,400 per new stock at ₹50,000. The portfolio includes a pre-existing ETF sleeve. All new experiments in this report trade individual stocks only. NIFTYBEES is a passive comparator. |
| Exit and holding | The paper path can settle stop/target orders, sell on a confirmed trend break, and honor qualifying broker-call exits. The mechanical backtest models a 15% stop, a 200-day close exit and a +100% target, with the drawdown purchase pause and the portfolio risk engine. There is no fixed maximum holding period in the standard swing replay. Intraday gaps and fallback fills can make paper executions differ from the daily simulator. |
| Costs | This account's recorded cost model uses 0.3% delivery brokerage per side, STT, exchange and SEBI fees, GST, stamp duty and a ₹23.60 depository charge per sale. The research applies 5 basis points of adverse market-order slippage per side. A ₹4,400 round trip costs roughly 1.6% including modeled slippage, with a bigger percentage hurdle for smaller fills. Modeled transaction charges exclude income tax and assume executable prices without circuit or queue constraints. |

Sources: [Scanner](../../src/data/universe.py), [swing rule](../../src/agents/rule.py), [LangGraph](../../src/workflow.py), [paper broker](../../src/engine/paper_broker.py), [risk engine](../../src/engine/risk_engine.py), [cost model](../../src/engine/costs.py) and [earlier research](../../STRATEGY.md).

## Forward paper evidence

At 14:46 IST on 23 December the recorded account equity was **₹50,409.32** on ₹50,000 contributed. Cash was ₹5,138.24 and invested value was ₹45,271.08, approximately **89.8%** of equity. That left roughly **₹97** under a 90% exposure cap at that mark. There were 18 positions, including two legacy index funds. A simple cash-flow-adjusted series across recorded marks returned approximately **+1.30%** with **−11.79%** maximum drawdown. It treats the first observed mark after each deposit as the deposit adjustment, so the values are approximate.

| Closed paper trades through 23 December | Result |
|---|---:|
| Trades / winners | 24 / 4 |
| Win rate | 16.7% |
| Gross realized P&L before recorded fees | −₹2,104.63 |
| Recorded trading charges | ₹558.26 |
| Net realized P&L | −₹2,662.89 |
| Average win / loss | +₹232.90 / −₹179.72 |
| Profit factor | 0.26 |
| Net expectancy per close | −₹110.95 |
| Mean holding time | 16.6 calendar days |
| Stops | 14, −₹2,728.34 net |
| Signal exits | 7, −₹552.42 net |
| Manual exits | 3, +₹617.87 net |

All these closes predate swing-v8. Swing-v8 made four buys and had no closed positions at the audit timestamp. Older winners were still in the portfolio, so the realized win rate does not measure the entire account strategy. The real-money database holds one test buy and one test sell for about ₹74 each, with no observed strategy fills to use as a real-money track record. The sector map and latest decision prices indicated about ₹13.6k of Industrials exposure, about 27% of total equity. This is a proxy for sector concentration, since the decision snapshots and portfolio mark are asynchronous.

The four profitable closes were SGMART (+₹394, manual), CUPID (+₹261, manual), LAURUSLABS (+₹230, signal) and HCLTECH (+₹47, signal). They lasted about 14–49 calendar days across three older versions. Two came from the standard screener, one from the pulse route, and one lacked a stored candidate source. This identifies where realized gains came from, with too few observations to attribute causality or infer why each move persisted.

### Were the blocked signals better uses of capital?

The audit found 144 distinct swing-v8 stock/bar records whose latest decision was a BUY rejected for lack of room. Of those, 83 had five-session labels, 63 had an archived open after the first recorded rejection on the label's entry date, and 56 could buy at least one whole share on the ₹4,400 budget. Only four were profitable after modeled costs. Their mean return was **−4.06%** before any consideration of closing a legacy holding. Across six paired bar dates with usable data, blocked signals averaged **−3.88%** after fees, while the available pre-v8 holdings averaged **−0.48%** marked to the same five-session outcome window. Each date receives equal weight.

That is evidence about one December sample, including overlapping returns and repeated symbols. The study uses archived after-decision opens and fixed horizon marks rather than the full rule exit path. The holding comparator uses the first rejection timestamp on each bar date. The study omits missing prices, marks existing holdings without forcing sales, and does not model a capital-constrained rotation portfolio. This evidence argues against releasing capital indiscriminately. An earlier portfolio replay of monthly forced replacement likewise underperformed on a fresh 2024 start, **+68% versus +85%** for keeping existing positions under their scheduled exits. [Audit script](../../scripts/research_swing_paper_audit.py) · [Trial register](research-trials.csv)

### Where entries and exits need evidence

- **Stop-losses and entry quality.** Stops accounted for most legacy realized losses, and the loss was already present before fees. Seven stopped trades had ten complete subsequent sessions in the local price coverage. One closed back above its original entry within ten sessions. This small test cannot separate premature entry, genuine trend failure and stop placement. It gives little support to blanket widening. Keep entry-to-exit price paths and analyze entry extension, adverse excursion and sector-relative weakness by entry cohort.
- **Winner retention.** In the matched ₹32,500 simulation, holding winners through rank 30 instead of rotating more aggressively improved recent results. The hold-longer package ended at ₹99,673 versus ₹62,113 for the mechanical swing-v8 comparator since 2024. It finished at ₹142,749 versus ₹156,689 in 2019–2023 with about 22 points deeper drawdown. CUPID contributed 76% of the recent winner-retention package's net gain. Excluding CUPID and STLTECH post hoc cut its recent ending equity to ₹32,465, although it still beat the tighter monthly rotation. This supports investigating unnecessary turnover, with uncertain performance as a replacement strategy. [Matched experiment](../../scripts/research_swing_matched.py)
- **Confidence.** The 374 labelled legacy BUY observations on 26 dates had a pooled Spearman correlation of **+0.011** between confidence and 20-session gross return. Overlaps, version changes and selection limit inference. All 321 deduplicated swing-v8 final BUY records in the audit used 0.75, so there is no cross-sectional confidence variation to rank. A fixed score is a permission threshold, not calibrated probability.
- **AI contribution.** Two recent stock/bar veto records were visible, and only one had a mature five-session outcome. The predeclared 20-session filings comparison therefore lacks the outcomes needed to establish incremental alpha. Earlier audit found vetoes rare and some dependent on inconsistent third-party fundamentals. The portfolio agent reads holdings, statements and research in a separate workflow. Its most directly testable swing role is supplying timestamped event flags and research candidates for comparison with the deterministic rule. [AI study and validation thresholds](../../STRATEGY.md#the-swing-ai-reviewed-and-swing-v8-2026-12-08-the-owners-decision) · [Portfolio report](../../src/portfolio/report.py)

## Research candidates and prior evidence

| Approach | Why it could work and operating rule | Repo evidence and data requirement |
|---|---|---|
| Volatility-adjusted intermediate momentum | A sustained rise with smaller daily moves may indicate more repeatable demand. Rank standard qualifiers using their 12-minus-1 return divided by observed volatility. Enter next open under identical risk rules and hold until the standard exit. | Free archived OHLCV. Too much volatility adjustment may favor low-beta names and discard strong leaders. NSE's momentum index uses a different, broader approach with six- and twelve-month volatility-adjusted inputs. |
| Sector-supported relative strength | A company can benefit from common sector flows. Blend the stock's standard momentum percentile with the ranking of its sector's trailing 63-session return among liquid peers. Review the ranking daily and keep existing exits. | Free OHLCV and local sector map. Small sectors are noisy, classifications can change and sector tilts can leave the portfolio concentrated. The simulation excludes the candidate from its peer calculation. |
| Breakout, retest and volatility contraction | Supply can thin during a consolidation, and a convincing breakout can reveal fresh demand. Suitable for clearly defined uptrends, with a predeclared stop and 10–25 session horizons. | Earlier delivery tests of a volume-confirmed 20-day breakout, an NR7 squeeze and quiet pullback/reversal lost after costs. A swing retest would require its own executable next-open rule and a prespecified false-breakout definition. |
| Reversal and trend continuation | A sharp down move within a stable trend might revert, particularly in liquid stocks. Earlier 2–20-session rules used RSI, lower closes, pullbacks and volume. | RSI pullbacks and short reversals lost on the observed Indian archive. Market washout and first 52-week-high breakout showed some positive estimates but failed the applicable reliability gates. |
| Earnings, accumulation and news | Information can take time to enter prices. A clean test would timestamp releases, compare surprises against contemporaneous expectations and hold for several weeks. Delivery percentage, volume and public filings can serve as separately testable proxies. | Prior earnings-surprise and filings-related work fell short of its gates. Historical filing coverage and point-in-time forecasts are thin. Volume and high delivery are ambiguous without a timing match and transaction-cost control. Fundamentals require point-in-time values and reliable corporate-action mapping. |
| Regime adaptation and position protection | The same entry rule can behave differently in trends and selloffs. Test market health as a prospective allocation input and compare identical conditions. | The stocks-only breadth cap reduced drawdown but lowered returns in both fresh-start tests. ATR stops, trailing variants and partial profit taking failed prior tests. A monthly cap rule is distinct from evaluating signal efficacy within predeclared daily market states. |

Primary research: [NSE Indices momentum methodology](https://niftyindices.com/indices/equity/strategy-indices/nifty200-momentum-30-index-static), [Moskowitz and Grinblatt on industry momentum](https://onlinelibrary.wiley.com/doi/abs/10.1111/0022-1082.00146), [Indian momentum, reversals and liquidity](https://www.sciencedirect.com/science/article/abs/pii/S0927538X23002640), and [George and Hwang's 52-week-high study](https://onlinelibrary.wiley.com/doi/10.1111/j.1540-6261.2004.00695.x). Validation guidance: [ML4T Transaction Costs](https://github.com/ml4t/skills/blob/main/concepts/transaction-costs/SKILL.md), [Sensitivity Analysis](https://www.skills.sh/ml4t/skills/ml4t-sensitivity-analysis) and [Walk-Forward CV](https://www.skills.sh/ml4t/skills/ml4t-walk-forward-cv).

## Chronological ranking model pilot

A fixed, regularized linear model scored five features from recorded BUY snapshots: 12-minus-1 momentum, RSI, distance above the 50-day average, ATR relative to price, and volume relative to its average. For each date it trained only on outcomes whose five-session exit was already behind it. It compared the top model pick with the top pure-momentum pick from identical eligible archived observations. A usable open had to follow the actual decision. The model had 428 affordable rows across 41 dates available for training and testing, with 22 dates meeting the minimum training and candidate counts.

The paired test averaged **−0.16% after costs for the model** and **+1.03% for momentum**. The model beat momentum on 10 dates and chose the same stock on three. Outcomes overlap and some stocks repeat, so the difference is descriptive. Selection is restricted to logged BUY candidates with affordable archived prices, and five-day performance is different from a complete swing hold. The model therefore gives no basis for adoption and does not answer whether undiscovered stocks could be ranked better. [Chronological pilot](../../scripts/research_swing_rank_pilot.py)

The timing correction matters. None of 632 first recorded BUY/rule-BUY observations with five-session labels was logged before the label's next-open timestamp. Archived label returns are valid as completed-bar factor labels, but starting at those opens would assume executions before the decisions were recorded. The account-level pilot and blocked-buy audit use later archived prices.

## Controlled portfolio ranking comparison

Both nonoverlapping periods start at ₹32,500. Each stock strategy uses the scanner, daily rules and costs described below. The sector experiment blends ranked sector strength with stock momentum. The 50% version checks sensitivity to a larger tilt. NIFTYBEES is held passively, with the modeled entry charge and no terminal liquidation charge, as with the marked equity of the stock portfolios.

| Period | Costs | Ranking | Ending equity | Net profit | Net return | CAGR | Drawdown | Sharpe | Sortino |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| 2019–2023 | 1× | NIFTYBEES | ₹68,107 | ₹35,607 | 109.6% | 16.3% | -36.3% | 0.97 | 1.34 |
| 2019–2023 | 1× | Swing-v8 momentum | ₹156,689 | ₹124,189 | 382.1% | 37.8% | -30.2% | 1.56 | 2.25 |
| 2019–2023 | 1× | Volatility-adjusted | ₹124,788 | ₹92,288 | 284.0% | 31.5% | -31.1% | 1.43 | 2.06 |
| 2019–2023 | 1× | Sector 25% | ₹149,951 | ₹117,451 | 361.4% | 36.5% | -27.2% | 1.64 | 2.37 |
| 2019–2023 | 1× | Sector 50% | ₹122,138 | ₹89,638 | 275.8% | 31.0% | -33.5% | 1.44 | 2.04 |
| 2019–2023 | 2× | NIFTYBEES | ₹67,688 | ₹35,188 | 108.3% | 16.1% | -36.2% | 0.97 | 1.33 |
| 2019–2023 | 2× | Swing-v8 momentum | ₹121,875 | ₹89,375 | 275.0% | 30.9% | -28.9% | 1.33 | 1.91 |
| 2019–2023 | 2× | Volatility-adjusted | ₹91,921 | ₹59,421 | 182.8% | 23.6% | -31.5% | 1.15 | 1.64 |
| 2019–2023 | 2× | Sector 25% | ₹157,240 | ₹124,740 | 383.8% | 37.9% | -30.6% | 1.64 | 2.35 |
| 2019–2023 | 2× | Sector 50% | ₹97,493 | ₹64,993 | 200.0% | 25.1% | -38.8% | 1.18 | 1.64 |
| 2024–Nov 2026 | 1× | NIFTYBEES | ₹38,645 | ₹6,145 | 18.9% | 6.3% | -15.2% | 0.56 | 0.82 |
| 2024–Nov 2026 | 1× | Swing-v8 momentum | ₹62,113 | ₹29,613 | 91.1% | 25.9% | -36.0% | 1.07 | 1.52 |
| 2024–Nov 2026 | 1× | Volatility-adjusted | ₹41,648 | ₹9,148 | 28.1% | 9.2% | -46.2% | 0.51 | 0.70 |
| 2024–Nov 2026 | 1× | Sector 25% | ₹62,197 | ₹29,697 | 91.4% | 25.9% | -33.2% | 0.98 | 1.37 |
| 2024–Nov 2026 | 1× | Sector 50% | ₹43,968 | ₹11,468 | 35.3% | 11.3% | -43.8% | 0.54 | 0.73 |
| 2024–Nov 2026 | 2× | NIFTYBEES | ₹38,432 | ₹5,932 | 18.3% | 6.1% | -15.2% | 0.54 | 0.79 |
| 2024–Nov 2026 | 2× | Swing-v8 momentum | ₹42,405 | ₹9,905 | 30.5% | 9.9% | -50.0% | 0.51 | 0.69 |
| 2024–Nov 2026 | 2× | Volatility-adjusted | ₹37,776 | ₹5,276 | 16.2% | 5.5% | -47.7% | 0.36 | 0.48 |
| 2024–Nov 2026 | 2× | Sector 25% | ₹40,984 | ₹8,484 | 26.1% | 8.6% | -39.4% | 0.44 | 0.59 |
| 2024–Nov 2026 | 2× | Sector 50% | ₹51,864 | ₹19,364 | 59.6% | 18.0% | -38.0% | 0.75 | 1.01 |

### What the ranking experiment changes

The 25% sector adjustment is the strongest of these three ranking challengers for reducing drawdown. It improved normal-cost maximum drawdown in both blocks, from −30.2% to −27.2% and from −36.0% to −33.2%. At standard costs its recent net profit was only ₹84 above plain momentum, while Sharpe fell from 1.07 to 0.98. The 50% sector adjustment and the volatility adjustment each lagged the control in both normal-cost periods. No challenger jointly improved net return and risk-adjusted return across both normal-cost periods.

Increasing fees and slippage can change which trades are affordable, when purchase limits pause trading, and which positions survive into subsequent signals. For example, the 25% sector variant ended with more money at doubled cost in the early block. Its closed trades and turnover also changed, so those stress paths cannot be interpreted as the same trades with a higher bill. The inconsistent outcomes support at most freezing a 25% sector candidate for record-only comparison. There is no evidence for promoting the 50% weighting or combining rank changes.

### Closed stock trades at standard costs

| Period | Ranking | Trades | Win rate | Avg win | Avg loss | Profit factor | Net/trade | Hold days | Fees | Turnover |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2019–2023 | Swing-v8 momentum | 92 | 38.0% | ₹3,766 | ₹-948 | 2.44 | ₹845 | 122.9 | ₹8,257 | 20.6× |
| 2019–2023 | Volatility-adjusted | 89 | 31.5% | ₹3,389 | ₹-640 | 2.43 | ₹627 | 123.8 | ₹6,760 | 18.9× |
| 2019–2023 | Sector 25% | 86 | 36.0% | ₹3,874 | ₹-677 | 3.23 | ₹964 | 132.3 | ₹6,812 | 18.5× |
| 2019–2023 | Sector 50% | 86 | 32.6% | ₹3,486 | ₹-713 | 2.36 | ₹654 | 132.1 | ₹6,700 | 18.7× |
| 2024–Nov 2026 | Swing-v8 momentum | 52 | 40.4% | ₹2,060 | ₹-767 | 1.82 | ₹375 | 126.6 | ₹3,649 | 11.8× |
| 2024–Nov 2026 | Volatility-adjusted | 59 | 30.5% | ₹1,512 | ₹-555 | 1.20 | ₹76 | 111.1 | ₹3,623 | 13.5× |
| 2024–Nov 2026 | Sector 25% | 58 | 31.0% | ₹2,748 | ₹-732 | 1.69 | ₹348 | 117.1 | ₹4,079 | 13.1× |
| 2024–Nov 2026 | Sector 50% | 55 | 27.3% | ₹2,227 | ₹-733 | 1.14 | ₹75 | 116.7 | ₹3,692 | 12.9× |

Turnover divides combined closed-trade buy and sell notional by average marked account equity over the block. This report uses the observed 89.8% invested reading for the forward account. Average historical utilization by variant is unverified because the simulator does not save daily cash and position balances. [Replay and metrics](../../scripts/research_swing_signal_rank.py)

## Record-only sector ranking pilot

The read-only comparison ran on the first observed morning scan on each swing-v8 signal date. It kept stock candidates that passed the ordinary scanner, retained their recorded quantitative and final BUY decisions, and compared the top affordable momentum pick with the top 75% momentum / 25% sector pick. Both used the same first five-minute open strictly after that batch finished and the same whole-share ₹4,400 budget. The five-session return uses delivery fees and adverse slippage on both ends. This tests paired picks without opening positions.

Among 11 eligible scans from 8–23 December, five pairs had sufficient archive coverage to measure the five-session return. The sector score changed the top pick on **one scan**. On the 15 December signal bar it picked SHILPAMED (−5.77% net) over CUPID (−10.27% net), a **+4.51 percentage point** difference before rounding. The rankings agreed on the four other measured scans. The December replay is retrospective and uses a partial set of sector peers reconstructed from the retained price archives. It is an execution and data-coverage check. The forward default starts with signal bars from 24 December and measures 20 sessions. An unavailable pair is left open. No eligible forward observations existed when the default was first checked.

```bash
PYTHONPATH=. venv/bin/python scripts/research_swing_sector_shadow.py
PYTHONPATH=. venv/bin/python scripts/research_swing_sector_shadow.py --from-date 2026-12-08 --through-date 2026-12-23 --horizon 5
```

[Record-only comparison](../../scripts/research_swing_sector_shadow.py)

## Execution and validation limits

- The rank comparison uses the same seven-slot sizing at 13.5% per target on a fresh ₹32,500 stock sleeve, identical affordability checks, and the costed daily simulator. Signals known at a close trade at the next open. The stock-sleeve replay is deterministic. It approximates AI confidence with 0.75 and lacks a historical replay of the pulse, filing veto and house-call inputs, so it is a controlled benchmark for ranking, not a reproduction of every paper decision.
- The available history uses current listed symbols and a current sector map. Sector gains are computed from past returns only, but this cannot undo survivorship or historical classification changes. The date windows were already visible in prior repo research. They test two different historical blocks with fresh capital, not an untouched holdout or a claim of walk-forward validation.
- The repo's simulation summarizes trade stats from closed fills. Unrealized positions remain included in marked equity, CAGR, Sharpe, Sortino and drawdown. Fees and turnover reported for closed trades omit entry costs on still-open lots from those particular columns. Equity includes all paid fees. The 5 bp baseline slippage and doubled-cost stress are models, with no live spread calibration, queue simulation, explicit market-impact model, or income-tax calculation. No leverage is used.
- A small descriptive regime check classifies entries as bullish if the prior NIFTYBEES close was above its 200-day average and up more than 2% over 21 sessions, and bearish if both were below the corresponding lines. There were 13 bearish entries totaling −₹1,142, two bullish totaling −₹366 and seven mixed totaling −₹940 among closed trades. Two lacked a sufficiently recent benchmark mark. All groups are negative and small. This is inadequate evidence for choosing a regime switch or inferring where the current version works.

## Forward paper validation

1. Record the existing rule and each promising score side by side at the decision timestamp, with candidate identity, eligibility, stock and sector ranks, fillability, and exact block reason. Preserve records for rejected and held stocks so the research samples include cases that never receive an order.
2. Freeze candidate rules, capital, commissions, fill convention and horizons before inspecting new outcomes. Reuse the existing deterministic risk engine, document how missing data is handled and retain the production strategy version for rollback. Invoke the existing filing veto telemetry with its quote checks, while keeping quantitative rank unaffected.
3. Judge 5-, 20- and 60-session outcomes and simulated changed picks against same-date controls. Use the 20-session horizon as the primary score, stratify by sector and regime, cluster uncertainty by date, and compare the best and worst groups after costs to test ranking monotonicity. Include realized profit factor and drawdown, mark open positions, and track the cost of replacing existing holdings.
4. Advance only after the frozen candidate shows positive incremental net return at the primary horizon and improved portfolio risk-adjusted return with drawdown at or below the control's. Check doubled costs, contribution concentration and sensitivity to nearby parameters. Require broad coverage across market conditions and mature signals before review. The [existing forward-test protocol](forward-tests.md) requires at least 30 dates and an 80%-power target based on a +3% net swing edge. Preserve the existing S8/S9 AI evidence thresholds for veto and catalyst changes.
5. A candidate that reaches the portfolio gate can run as an isolated paper account with the same starting stock allocation and limits. Any promotion decision should use the fresh paired results. Keep the production defaults and all real-money and intraday paths as they are. This investigation added only research programs, the experiment register and this report.
