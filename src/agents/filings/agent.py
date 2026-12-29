"""The swing AI since swing-v8: the price rule decides, and the AI may only block a rule BUY for a reason it can cite.

Why (STRATEGY.md, 2026-12-08): the analyst + critic design it replaced (swing-v7, technical-v13; in git history) was shown the chart the
rule had already read and Yahoo company numbers that were wrong for about 15% of stocks (negative quarterly sales, 0%
promoter holding); its blocks came from the critic and did not repeat when asked again. What a language model has been shown
to read usefully is published news. So:

  * the rule's verdict (`mechanical_action`, the surging-sector rule included) is the call; a rule HOLD is a HOLD, and the AI
    never adds a stock or sells one (exits are the trend exit, the stop and the house-call exit);
  * a rule BUY with no filing and no broker call in the last 30 days is bought without asking (nothing to read);
  * otherwise the AI reads those filings and the call (src.agents.filings.evidence) and may answer BLOCK with a reason from a
    fixed list, citing an item and quoting it. The block stands only if the quote is in that item AND a second, independent
    ask blocks for the same reason; anything less and the rule's BUY stands;
  * if the AI cannot answer, the rule's BUY stands (it used to stop all buying) and the outage is still reported.

The agent keeps the name "technical" so the decisions table, the reports and the S2 test read it in the same slot."""

import logging
from typing import Callable, List, Optional

from src.agents.base import LEAD, AgentContext
from src.agents.filings.evidence import Evidence, as_json, good_news, house_evidence, quote_found, reason_fits, recent_filings
from src.agents.filings.prompts import filings_prompt
from src.agents.filings.schemas import FILINGS_SCHEMA, FilingsVerdict
from src.agents.rule import mechanical_action
from src.data.house_calls import prompt_line
from src.engine.agent_signal import AgentSignal, SignalDetails
from src.engine.enums import Action
from src.llm import LLMClient, LLMUnavailable

log = logging.getLogger(__name__)

CONFIDENCE = 0.75  # the backtests' stand-in for the AI (src.research.live_backtest.DEFAULT_CONFIDENCE): sizing is flat anyway


class FilingsAgent:
    name = "technical"
    role = LEAD

    def __init__(self, llm: LLMClient, news_sessions, now_fn: Optional[Callable] = None):
        self.llm, self.news_sessions, self.now_fn = llm, news_sessions, now_fn

    def _evidence(self, ctx: AgentContext) -> List[Evidence]:
        try:
            items = recent_filings(self.news_sessions, ctx.symbol, self.now_fn() if self.now_fn else None)
        except Exception as e:  # the news database is the intraday bot's; a read failure must not stop the swing bot
            log.warning("filings for %s could not be read (%s: %s): judged without them", ctx.symbol, type(e).__name__, e)
            items = []
        try:
            house = house_evidence(ctx.house(), prompt_line)
        except Exception as e:
            log.warning("house call for %s could not be read: %s", ctx.symbol, e)
            house = None
        return items + ([house] if house else [])

    def _ask(self, ctx: AgentContext, items: List[Evidence]) -> FilingsVerdict:
        return self.llm.structured_call(filings_prompt(ctx.symbol, items), FilingsVerdict, FILINGS_SCHEMA)

    @staticmethod
    def _accepted(verdict: FilingsVerdict, items: List[Evidence]) -> Optional[str]:
        """None when the block is backed by its quote, else why it is not."""
        cited = next((e for e in items if e.id == verdict.evidence_id.strip().upper()), None)
        if verdict.category == "none":
            return "a block without a reason"
        if cited is None:
            return f"it cited {verdict.evidence_id!r}, which is not one of the items shown"
        if not quote_found(verdict.quote, cited):
            return f"its quote is not in {cited.id}"
        if not reason_fits(verdict.category, cited):
            return f"{cited.id} is not the kind of item {verdict.category} needs"
        return None

    def analyze(self, ctx: AgentContext) -> AgentSignal:
        try:
            pulse = ctx.pulse()
        except Exception:
            pulse = None
        rule = mechanical_action(ctx.snapshot, pulse)
        if rule != Action.BUY:
            return AgentSignal(
                action=rule, confidence=CONFIDENCE, reasoning=f"rule {rule.value}: the price rule did not select it",
                details=SignalDetails(tier="rule", rule_alignment="agree"),
            )  # fmt: skip
        items = self._evidence(ctx)
        details = SignalDetails(tier="rule", rule_alignment="agree", evidence_json=as_json(items), good_news_ids=good_news(items))
        if not items:
            return AgentSignal(
                action=Action.BUY, confidence=CONFIDENCE, reasoning="rule BUY: nothing published in 30 days", details=details
            )
        details.tier = "filings"
        try:
            first = self._ask(ctx, items)
        except LLMUnavailable as e:
            details.ai_failed, details.ai_error = True, str(e)[:300]
            return AgentSignal(
                action=Action.BUY, confidence=CONFIDENCE, details=details,
                reasoning=f"rule BUY: the filings check could not run ({str(e)[:120]}), so the rule's call stands",
            )  # fmt: skip
        details.raw_model = first.raw_model or None
        if first.decision == "BUY":
            return AgentSignal(
                action=Action.BUY, confidence=CONFIDENCE, reasoning=f"rule BUY; filings check: {first.reasoning}", details=details
            )
        why_not = self._accepted(first, items)
        if why_not is None:
            try:
                second = self._ask(ctx, items)
                if second.decision != "BLOCK" or second.category != first.category:
                    why_not = f"a second ask did not repeat it (it said {second.decision} {second.category})"
                elif self._accepted(second, items) is not None:
                    why_not = f"the second ask's {self._accepted(second, items)}"
            except LLMUnavailable:
                why_not = "the second ask could not run"
        if why_not is not None:
            details.block_rejected = f"{first.category} on {first.evidence_id}: {why_not}"
            return AgentSignal(
                action=Action.BUY, confidence=CONFIDENCE, details=details,
                reasoning=f"rule BUY; a proposed block was not accepted ({details.block_rejected})",
            )  # fmt: skip
        details.block_category, details.block_evidence, details.block_quote = first.category, first.evidence_id, first.quote
        details.rule_alignment = "deviate"
        return AgentSignal(
            action=Action.HOLD, confidence=CONFIDENCE, details=details,
            reasoning=f"filings check BLOCKED the rule BUY: {first.category} ({first.evidence_id}: \"{first.quote}\"). {first.reasoning}",
        )  # fmt: skip
