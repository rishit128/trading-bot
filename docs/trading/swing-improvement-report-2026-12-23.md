# Swing strategy improvement report (2026-12-23)

**Recommendation: keep `swing-v8` unchanged.** Three replacement rules looked better on 2018-2026 data. None passed the one-time
test on 2006-2016 data that had never been looked at. No trading rule, position size or real-money setting was changed.

Companion document from a separate session: [swing-signal-research-2026-12-23.md](swing-signal-research-2026-12-23.md) (paper-account
audit, sector ranking). It reaches the same decision. Every trial, failures included, is in [research-trials.csv](research-trials.csv).

Labels: **[V]** measured here. **[H]** a hypothesis, not proven.

## 1. Current performance [V]
- Paper account, to 23 Dec: 24 closed trades, 4 winners, net -Rs 2,663, profit factor 0.26. 14 of them hit the 15% stop and lost
  Rs 2,728 between them. Open winners are not in these figures, and all 24 trades predate swing-v8, so they do not judge it.
- 26% of BUY candidates fell 15% within 20 sessions. The bot's confidence barely ranks outcomes (correlation about 0.1).
- Fees on these trades were 1.82%. The fixed Rs 23.60 per sale weighs heavily on small positions.

## 2. Root causes
- [V] Momentum has been weak since October 2024: the five momentum and alpha funds measured lost 4% to 11% a year.
- [V] The edge depends on the market: the top-ranked stocks beat the average stock by 3.8% a quarter in rising markets, 2.3% in
  sideways ones and 0.7% in falling ones.
- [V] About 35% of picks touch -15% within a quarter and on average recover 6-9% by its end.
- [H] The stop therefore sells some normal swings. Removing it is NOT supported: with the live ranking it gained little and deepened
  the falls (-35% against -33%).
- [V] With 7 stock positions, luck in which stocks are available matters a lot. Results are quoted as medians over 40 random subsets.

## 3. Method
- Angel One daily prices. The 300 most traded stocks at each date, Rs 50 minimum price, one year of history.
- Rs 32,500 (the stock part of the account), whole shares, real delivery fees, 0.05% slippage a side, bought at the next open.
- Each rule was run on the same 40 random 70% subsets of the market and compared with the live rules subset by subset.
- Look-ahead audit: all 17 signals were identical with future data removed. A random ranking earned 15.3% a year, near the
  average stock's 16.3%, against 23.6% for the live ranking in the same check.
- The rules, periods and pass mark for the final test were written down before its data was downloaded.

## 4. Experiments on 2017-2026 data [V]

| Experiment | Result |
|---|---|
| 17 ranking signals | Only momentum types work over a quarter, including the live one (+2.85% a quarter, t 2.95). Failed: 52-week high, low volatility, low beta, reversal, volume and others |
| Trained ranking model (walk-forward ridge, 15 signals) | Failed: 4.2% a quarter worse than the live ranking (t -2.52) |
| Monthly rotation (the candidate named in advance) | Failed: ahead of live in only 4 of 11 three-year windows |
| Market trend filter, 5 or 12 slots, tighter or looser holding, other variants | None passed the pass mark in both halves |
| Three finalists | Ahead of live in 5 to 7 of 11 windows: modest, so sent to the final test |

The finalists: **A** market-adjusted momentum ranking without the 15% stop (`live_res_ns`); **B** the same ranking with the stop and 12
positions (`live_res_12`); **C** quarterly review on two averaged momentum ranks (`q_two`).

## 5. Final test, 2006-2016, run once [V]
Pass mark: higher return AND higher Sharpe than live in at least 70% of subsets in BOTH periods, worst fall no more than 2 points
deeper, and not behind live at double costs.

| Median of 40 subsets | Oct 2006 to Sep 2011 | | | Oct 2011 to Sep 2016 | | | Verdict |
|---|---|---|---|---|---|---|---|
| | Return a year | Beat live: return / Sharpe | Worst fall | Return a year | Beat live: return / Sharpe | Worst fall | |
| Live rules | 5.9% | - | -65.9% | 36.5% | - | -28.1% | baseline |
| A | 10.4% | 80% / 80% | -64.8% | 35.1% | 35% / 60% | -30.8% | **Fail** |
| B | 5.4% | 58% / 58% | -65.6% | 33.9% | 35% / 78% | -29.9% | **Fail** |
| C | -1.6% | 20% / 25% | -83.3% | 32.3% | 28% / 25% | -32.8% | **Fail** |
| Average stock (no costs) | 1.4% | 33% / 33% | -74.1% | 16.9% | 10% / 15% | -27.8% | |

- The market-adjusted ranking has no values until 2 Nov 2006. Before seeing any return, an equal start (Dec 2006) was added as an extra
  hurdle. From it A and B were ahead (93% and 80% of subsets) and C was not. That does not rescue them: all three fail 2011-2016.
- At double costs A and B stay behind live on return in 2011-2016.
- A is the most interesting failure: better in the 2006-2011 crash period, no better in the rally. Choosing it now would be fitting to
  this test. This period is now used and cannot serve as an untouched test again.

## 6. Risk: the most important finding [V]
**The live rules fell about 66% (median) in the 2006-2011 period, which includes the 2008 crash.** The 15% stop and the 200-day exit did
not prevent it, and no finalist fixed it. The simulation covers the stock part only and leaves out the bot's ETF sleeve, 90% exposure
cap and drawdown pause, so the whole account should fall less; by how much was not measured. Weigh this before `REAL_TRADING` is
turned on.

## 7. Against simply holding a fund [V]
Return a year after fees. Stock results are flattered (section 10); fund results are not.

| | Since 2019 | Since Nov 2023 | Since Oct 2024 |
|---|---|---|---|
| Live rules (simulated) | 27.9% | 26.3% | 7.7% |
| NIFTYBEES | 12.5% | 9.8% | -0.9% |
| MOM30IETF | not listed | 8.6% | -10.6% |
| GOLDBEES | 19.4% | 29.4% | 28.6% |

The live rules led every stock fund on return, with much deeper falls (-42.5% against -15.2% for NIFTYBEES since Nov 2023).

## 8. Implementation
No strategy change, so there is nothing to roll back. One reliability fix went live in the swing bot: the AI outage alert now names the
cause and repeats daily (see STRATEGY.md).

## 9. Forward paper plan
- `swing-v8` continues as it is. S8 and S9 (STRATEGY.md) keep judging the AI's blocks and good-news buys.
- No side-by-side trial is started, because no rule earned one.
- Judge swing-v8 on its own closed trades, not on the 24 older ones.
- Optional, needs the owner's approval: record rule A's picks beside the live ones without trading them. New data is the only fair
  way left to test it.

## 10. Limitations
- Only companies still listed today are included, so all stock returns are too high, most of all in 2006-2016. Comparisons between
  rules are more reliable than the returns themselves. The gap to the funds is an upper bound.
- The simulator leaves out the AI check, sector-pulse and broker-call buys, circuit limits and taxes.
- Many ideas were tried on 2017-2026 data, so its best results are partly luck. That is why the final test decides.

## 11. Sources
- [IIM Ahmedabad momentum data and drawdowns](https://faculty.iima.ac.in/iffm/legacy/drawdown.php)
- [Alpha Architect on momentum crashes](https://alphaarchitect.com/2016/08/10/taming-the-momentum-roller-coaster-fact-or-fiction/)
- [MIT thesis](https://dspace.mit.edu/handle/1721.1/114876)
- Nifty200 Momentum 30 whitepaper (search summary only, not downloaded)

The scripts behind this report were removed on 2026-12-25 at the owner's request and were never committed, so these results cannot be
re-run without rewriting them. The register's `source` column still names them.
