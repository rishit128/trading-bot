# AI workflows

Where the AI is used, where it is not, and how its failures are contained.

## Where the AI is used

| Use | Where | Output | Consumed by |
| --- | --- | --- | --- |
| **The filings check** (swing-v8): for a rule BUY whose stock has filings or a broker call in the last 30 days, one call that may BLOCK the buy for a listed, quoted reason (checked in code, repeated once) | `agents/filings`, prompt `filings-v1` | `FilingsVerdict` → `AgentSignal` (the rule's BUY, or HOLD when blocked) | `combine_signals` → the risk engine |
| Labelling exchange filings (event type, direction, key numbers) for the news account and the filings check | `news/watcher.py` | the `news_filings` rows | the news account, the filings check |
| The portfolio note: a short plain-language note on your real holdings | `app/portfolio_agent.py` | one string | Telegram, **never an order** |
| Nothing else. The breakout, gap-only and broker-calls accounts use **no AI**. | | | |

The check's job is narrow on purpose: the earlier analyst designs (chart + Yahoo company data + market, with a critic; removed
2026-12-08) blocked on bad data and changed their answers when asked again (STRATEGY.md, 2026-12-08). Whether the block adds
value is judged forward by test S8 in the daily test tracker.

## The workflow (LangGraph)

Three small graphs in `workflow.py`, built from whatever agents are registered (today: one):

```
cycle:     open_cycle → select_universe → [one parallel analysis per stock] → execute_cycle
analysis:  fetch_data → (this bar already decided? → collect) | (agent_technical [the filings check] → collect)
decision:  decide → (risk approved? → execute) | end
```

What LangGraph provides here: parallel analysis of many stocks (the slow, AI-bound part) with a bound on concurrency, a
conditional edge that skips the AI when this session's bar was already decided, and a retry on the data fetch. The decisions
and orders then run **one stock at a time in a fixed order** so risk limits and cash are evaluated against fresh state. The graph
knows the application only through the small `CycleServices` interface (`test_cycle_services`). It is more machinery than one
agent strictly needs; it is kept because it works, is tested, and the lead/advisor roles allow a second agent without graph
changes. If it is ever replaced by plain functions, `test_characterization` pins the behaviour to preserve.

## Model routing and failure handling (`llm/client.py`)

- **Models** are tried in order: `OPENROUTER_MODEL`, `OPENROUTER_FALLBACK_MODEL`, then the built-in list. All are free models.
- **Settings**: temperature 0 (the same bar must get the same answer), hidden "reasoning" off (it eats the token budget),
  requests paced at one every 3 s and at most 2 in flight (the free tier allows about 20 a minute).
- **Failures are classified**: `transient` (rate limit, timeout, 5xx: retried with backoff, honouring `Retry-After`),
  `format` (invalid JSON or schema: retried once), `truncated` (token limit: retried with a larger budget), `permanent` (model gone,
  auth: skip that model). A whole call has a 180 s budget.
- **Circuit breaker**: a model that fails 3 whole calls in a row is benched for 5 minutes so the others answer first.
- **Output is validated**: JSON schema on the way out (`response_format`), pydantic on the way in. A model cannot set the
  `degraded` flag; only our fail-safe does.
- **Observability**: the model that answered (`raw_model`) is stored on every decision; each cycle logs a health line per model
  (calls that worked, failures by kind, benched models, average latency). **Token and cost accounting is not recorded** (all
  models are free today); add it before a paid model is configured.

## Safety rules (each enforced by tests)

1. **The AI cannot bypass the risk engine.** Its output is one input to `combine_signals`; sizing and approval are plain code.
2. **Invalid or missing output → the rule's call stands.** The AI can only turn a rule BUY into a HOLD, and only with a block
   whose quote is in the cited filing, whose filing fits the reason, and which a second ask repeats; anything else is
   recorded as a rejected block and the rule's BUY goes ahead.
3. **A model cannot create an order.** It never adds a stock the rule did not pick and never sells. If every model fails in
   a cycle, the bot says `LLM UNAVAILABLE` and buys on the rule alone until it recovers.
4. **The check sees only what was published**: the stock's stored filings and the broker call, each with an id it must cite;
   no chart, valuation or Yahoo company numbers.
5. **Prompts, schemas and features are versioned** (`PROMPT_VERSION`, `FEATURE_VERSION`, `SCHEMA_VERSION` in `versions.py`) and
   stored with each decision; `test_prompt_versions` fingerprints every prompt, so changing wording without bumping the version
   fails. `scripts/replay_decision.py` rebuilds the exact prompt a stored filings-check decision saw.
6. **One answer per stock per bar**: the recorded decision is reused across cycles and restarts (a noisy model flipping
   HOLD → BUY on a repeated question once caused a buy on the flip).
7. **Research agents cannot change live settings**: nothing under `research/`, `ops/` or `learning/` is imported by production
   code, and a deploy never overwrites the server's `.env`.
8. **The AI is not backtested on past dates**: it knows how those dates ended, so the result would be meaningless. It is
   evaluated forward only.
