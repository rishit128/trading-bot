"""`AgentSignal.details` is typed: what is written to the audit table keeps a stable shape, and old rows (the removed
analyst AI's, with its critic, decision-memory and market-context sections) still load."""

import json

import pytest

from src.engine.agent_signal import AgentSignal, SignalDetails
from src.pipeline import details_columns

REAL_TOP_LEVEL = {"action", "confidence", "degraded", "details", "raw_model", "reasoning"}
EVIDENCE = [
    {"id": "F1", "date": "2026-12-01", "kind": "results", "direction": "down", "text": "subject: results | profit fell 40%"}
]


def full_signal():
    """A swing-v8 filings check that blocked a rule BUY, as the agent records it."""
    details = SignalDetails(
        tier="filings",
        raw_model="m",
        rule_alignment="deviate",
        evidence_json=EVIDENCE,
        good_news_ids=[],
        block_category="profit_fall",
        block_evidence="F1",
        block_quote="profit fell 40%",
    )
    return AgentSignal(action="HOLD", confidence=0.75, reasoning="filings check BLOCKED the rule BUY", details=details)


def test_the_stored_json_has_a_stable_shape():
    stored = full_signal().to_json_dict()
    assert set(stored) == REAL_TOP_LEVEL
    details = stored["details"]
    assert details["evidence_json"] == EVIDENCE and details["block_category"] == "profit_fall"
    assert "reflection" not in details and None not in details.values()  # unset sections are absent, not stored as nulls
    json.dumps(stored)  # and it is plain JSON


def test_a_signal_survives_the_round_trip_through_the_audit_table():
    original = full_signal()
    restored = AgentSignal(**json.loads(json.dumps(original.to_json_dict())))  # what replay does
    assert restored.action == original.action and restored.confidence == original.confidence
    assert restored.details == original.details


def test_a_real_stored_row_from_before_this_change_still_loads():
    """A trimmed copy of a live decision written by the old agent (learning/context sections, pattern_id, a future key)."""
    legacy = {
        "action": "BUY",
        "confidence": 0.6,
        "reasoning": "r",
        "degraded": False,
        "raw_model": None,
        "details": {
            "tier": "cot",
            "raw_model": "nvidia/nemotron-3-super-120b-a12b:free",
            "edge_confidence": 0.5,
            "confluence_score": 4,
            "risks": ["gap"],
            "reasoning_chain": {"trend": "t", "overbought": "o", "volume": "v"},
            "rule_alignment": "agree",
            "falsification": "a close below 240",
            "base_confidence": 0.6,
            "pattern_id": "P>MA50+MA50>MA200|RSI50",
            "learning": {"win_rate": 0.4},
            "context": {"regime": "bull"},
            "adjusted_signal_confidence": 0.6,
            "adjustment_reason": "self-critique cut confidence to 0.60",
            "reflection": {
                "biggest_risk": "b",
                "what_proves_us_wrong": "w",
                "bias_check": ["anchoring"],
                "conviction_adjustments": [{"stage": "step1_technical", "conviction": 0.6}],
                "final_action": "BUY",
                "final_confidence": 0.6,
                "base_confidence_entering": 0.6,
                "humility_reduction": 0.1,
                "critic_confidence": 0.4,
                "upheld": True,
            },
            "a_key_from_the_future": 1,
        },
    }
    signal = AgentSignal(**legacy)
    assert signal.details.tier == "cot" and signal.details.reflection.upheld is True
    assert signal.details.reasoning_chain.company is None and signal.details.company_json is None
    assert signal.action == "BUY" and signal.details.raw_model.startswith("nvidia")


def test_invalid_values_are_rejected_instead_of_silently_accepted():
    with pytest.raises(ValueError):
        SignalDetails(tier="turbo")  # not one of the tiers
    with pytest.raises(ValueError):
        SignalDetails(rule_alignment="maybe")


def test_the_decision_columns_are_derived_from_the_typed_details():
    cols = details_columns(full_signal().details)
    assert cols["rule_alignment"] == "deviate" and cols["raw_model"] == "m"
    assert cols["falsification"] == "profit fell 40%"  # the block's quote
    assert cols["adjustment_reason"] == "filings check blocked: profit_fall (F1)"
    rejected = details_columns(SignalDetails(tier="filings", block_rejected="profit_fall on F1: its quote is not in F1"))
    assert rejected["adjustment_reason"].startswith("filings check: block not accepted")
    assert details_columns(None) == {}
    assert details_columns(SignalDetails())["risks_json"] is None and details_columns(SignalDetails())["bias_check"] is None
