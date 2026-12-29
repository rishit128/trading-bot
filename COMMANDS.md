# Commands cheat sheet

Everything you'd actually type, in one place. The bots run on this laptop. Run from the project folder
(`/home/rishit/trading bt/trading-bot`) with `source venv/bin/activate` run first, unless a section says otherwise. Full explanations are in
`README.md` — this file is just "what do I type."

## Running the bots (on this laptop)

```
./scripts/start_bots.sh                    # start the swing bot and the intraday bot in the background (safe to re-run)
pgrep -af main.py                          # are both running? (--loop 30 --live --holdout and --intraday --live)
tail -f logs/watchdog.log                  # what the watchdog found and did (scripts/watchdog.py, every 2 minutes from cron)
./venv/bin/python scripts/shadow_report.py # record-only tests: news-backed breakouts, AI against the rule, the 09:30 feed check
tail -f logs/bot.log                       # watch the swing bot live (Ctrl+C stops watching, not the bot)
tail -f logs/intraday.log                  # watch the intraday engines (ORB, gap-only, news, broker calls)
pkill -f "main.py --loop"; pkill -f "main.py --intraday"                              # stop both
pkill -f "main.py --loop"; pkill -f "main.py --intraday"; sleep 5; ./scripts/start_bots.sh   # restart (after changing .env or code)
```
Cron starts both about a minute after the laptop boots. Keep the laptop on, awake and online from 09:15 to 15:30 on trading
days: the bots only trade while it is running. Settings are in `/home/rishit/trading bt/.env` (one folder above this one).

## Telegram (no terminal needed)

```
/status              equity, cash, mode
/positions           open positions with profit/loss
/history              closed trades
/pnl                  profit/loss by day and week, every paper account and all combined
/intraday             intraday (breakout) account and open positions; /intraday_history for its closed trades
/gaponly              gap-only paper account (the 2% gap bought at 09:30); /gaponly_history
/news                 news-catalyst paper account (exchange filings read by the AI); /news_history
/portfolio            read your real Integrated account (read-only); it will ask for the OTP here
/research_start       each morning (~9:00): log in once (OTP here); the broker's research calls are read every 10 min until 15:35
                      and used by the swing bot (extra candidates + a line in the AI prompt) and the breakout engine
/research_stop        end the research watch early (logs out)
/pause                stop placing new orders
/resume               allow orders again
```
Automatic messages: a weekly learning report (Mondays: outcomes labelled, AI vs the plain rule, holdout reserve),

## Checking things on this PC

```
python main.py --report          # paper account: equity, trades, win rate, fees, exits
python main.py --positions       # every open position (P&L, buy date), closed-trade history, overall status
python main.py --screen          # scan all NSE stocks, print today's top candidates (~1 min)
python main.py --check           # test keys and connectivity (OpenRouter, broker, Yahoo, Telegram)
python main.py --graph           # print the LangGraph workflow diagrams
```

## Running the bot by hand, in a terminal (what start_bots.sh does for you)

```
python main.py                    # one dry-run cycle: scan + AI + risk check, records decisions, trades nothing
python main.py --loop 30          # repeat every 30 min while NSE is open (dry run)
python main.py --loop 30 --live   # same, but trade in the built-in paper simulator
python main.py --intraday [--live]     # intraday breakout engine, its own paper account
python main.py --intraday-report       # the intraday accounts (breakout, gap-only, news, broker calls): positions, history, status
python main.py --rebound              # update the Market Rebound paper account from saved bars
python main.py --rebound-report       # show Market Rebound cash, positions and recent closed trades
python main.py --rebound-refresh      # refresh the benchmark and update the paper account
```
**Don't start a second copy while the background bots are running** — they'd fight over the same Telegram bot and databases.

## The real-portfolio agent, on this PC 

```
python -m src.portfolio setup              # mobile, MPIN, customer ID -> Windows Credential Manager
python -m src.portfolio check              # what is stored, masked
python -m src.portfolio forget [--profile]  # delete the stored details (and the browser profile)
python main.py --portfolio --show          # run it once without the trading bot running
```

## Tests and code checks (before trusting a change)

```
python -m pytest                 # ~855 offline tests (no network, no keys), a few minutes; add --cov for coverage
python -m ruff check .           # lint (rules and settings: pyproject.toml)
python -m ruff format --check .  # formatting; `python -m ruff format .` fixes it
python -m mypy                   # type-checks the whole application
python -m bandit -r src main.py -q            # static security checks
python -m pip_audit -r requirements.txt --no-deps   # known vulnerabilities in the pinned dependencies
```

## Research and analysis scripts

```
scripts/test_openrouter_api.py             # tries each configured AI model with a real call (safe)
scripts/reconcile_paper.py                 # rebuilds cash from recorded fills, flags any mismatch
scripts/paper_report.py                    # full history, both accounts: every trade, P&L by day/week/total
scripts/analyze_mistakes.py                # judges every analysed stock against what then happened
scripts/intraday_archive.py status|refresh|import-cache   # the archive of 5-minute bars (fills itself while the engine runs)
scripts/score_house_calls.py                # the broker's research calls scored on the price (targets, stops, direction), not on the portal's own exits
scripts/angel_report.py [--days 5]          # Angel One vs Yahoo bars per session (timing, agreement) and the clean-session count
scripts/news_report.py [--sample 30]       # news-catalyst gate 1: do material filings move as the AI said? + labels to check by hand
scripts/intraday_data_quality.py           # the intraday engines' live data vs the final bars (verdict after 10 sessions)
scripts/backtest_intraday.py [--strategy orb|gaponly] [--bars-file F]   # the LIVE engine replayed over stored sessions (PAPER_INITIAL_CASH by default: Rs 25,000)
scripts/audit_intraday.py                  # does the intraday rule beat a random entry? which filters add anything?
scripts/backtest_live_config.py [--index 0|50|100|500]   # the live swing setup on 10 years of history (0 = every NSE stock)
```
Run any of these with `python scripts/<name>.py` (some accept `--help` for their options).

Market Rebound has a separate `rebound.db` ledger funded with ₹25,000 of virtual cash.
The watchdog updates it after the market close when the existing cron job is installed.
It records signals at the close and books paper fills at the next session's archived open.
From 29 December 2026 the paper account uses Confirmed Rebound. A five-session
NIFTYBEES drop of at least 3%, elevated prior India VIX (top quartile) and a 1%
bounce trigger the daily scan. It ranks mapped stocks by 20-session median traded
value, keeps the top 500, then watches up to five same-sector peers closest to flat.
A second positive market close queues next-open entries at ₹5,000 per stock.
A 5% closing basket loss queues an exit at the next open. Otherwise the holding
period is 20 sessions. Gaps can produce losses larger than 5%.
The scan uses Yahoo daily bars and Angel One data with a separate local cache.
Insufficient coverage blocks the session for retry. The optional user timer runs
at 16:05, 18:05 and 20:05 IST on weekdays. The original research script still
replays the legacy rule. Use scripts/research_rebound_confirmation.py for comparison.
