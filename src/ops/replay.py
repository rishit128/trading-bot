"""Re-examine a stored decision: what the model was shown, what each agent said, and whether the rules reproduce the result.

The AI's own answer cannot be regenerated (models are not deterministic), but everything around it can: the exact prompt
is rebuilt from the stored indicator inputs and the company/market data stored with the lead agent's signal, and the
combination of the stored signals is recomputed."""

import json
from dataclasses import dataclass
from typing import Dict, Mapping, Optional

from src.agents.base import ADVISOR, LEAD
from src.agents.filings.evidence import Evidence
from src.agents.filings.prompts import filings_prompt
from src.data.indicators import Snapshot
from src.database import DecisionRecord
from src.engine.agent_signal import AgentSignal
from src.engine.enums import Action, DecisionSource
from src.engine.rules import trend_broken
from src.engine.strategy import TREND_EXIT_PREFIX, combine_signals

DEFAULT_ROLES = {"technical": LEAD, "sentiment": ADVISOR}


@dataclass(frozen=True)
class Replay:
    """A stored decision re-examined: inputs, prompt, signals and whether the rules reproduce it."""

    decision_id: int
    symbol: str
    inputs: Optional[Snapshot]
    prompt: Optional[str]
    signals: Dict[str, Optional[AgentSignal]]
    stored_action: str
    stored_confidence: float
    recomputed_action: Optional[str]
    rule_based: bool
    reproduced: Optional[bool]
    versions: Optional[dict]  # prompt/feature/strategy stamps recorded with the decision


def replay(record: DecisionRecord, roles: Mapping[str, str] = DEFAULT_ROLES) -> Replay:
    """`reproduced` is True/False when the stored inputs allow a check, None when they were not recorded (older rows)."""
    snap = Snapshot(**json.loads(record.snapshot_json)) if record.snapshot_json else None
    signals = {n: AgentSignal(**s) if s else None for n, s in json.loads(record.signals_json or "{}").items()}
    if record.decision_source:  # recorded explicitly: no need to guess from the wording
        rule_based = record.decision_source in (DecisionSource.TREND_EXIT, DecisionSource.HOUSE_EXIT)
    else:  # a row from before the column existed
        rule_based = record.reasoning.startswith(TREND_EXIT_PREFIX)
    if record.decision_source == DecisionSource.HOUSE_EXIT:
        recomputed: Optional[Action] = Action.SELL  # the ended call is recorded with the decision; the rule only sells
    elif rule_based:
        recomputed = (
            Action.SELL
            if snap is not None and trend_broken(snap.price, snap.ma50 if "50-day" in record.reasoning else snap.ma200)
            else None
        )  # a deterministic override, not an AI call
    else:
        recomputed = combine_signals(signals, roles).action if signals else None
    lead = signals.get("technical")
    shown = lead.details if lead is not None and lead.details is not None else None
    # the filings check's prompt (swing-v8) from the evidence it recorded; earlier decisions' analyst prompts are not rebuilt
    # (that code was removed on 2026-12-08: git history has it)
    prompt = (
        filings_prompt(record.symbol, [Evidence(**e) for e in shown.evidence_json])
        if shown is not None and shown.tier == "filings" and shown.evidence_json
        else None
    )
    versions = None
    if record.prompt_version or record.feature_version or record.strategy_version:
        versions = {"strategy": record.strategy_version, "prompt": record.prompt_version, "feature": record.feature_version}
    return Replay(
        decision_id=record.id,
        symbol=record.symbol,
        inputs=snap,
        prompt=prompt,
        signals=signals,
        stored_action=record.final_action,
        stored_confidence=record.final_confidence,
        recomputed_action=recomputed,
        rule_based=rule_based,
        reproduced=None if recomputed is None else recomputed == record.final_action,
        versions=versions,
    )
