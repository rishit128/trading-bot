"""What the swing AI returns: a BUY or a BLOCK with its cited reason (validated on the way in, constrained on the way out)."""

from typing import Literal

from pydantic import BaseModel, field_validator

from src.agents.filings.prompts import CATEGORIES

Category = Literal[
    "none",
    "fraud_governance",
    "regulator_action",
    "promoter_selling_or_pledge",
    "profit_fall",
    "broker_sell",
    "pending_corporate_event",
]


class FilingsVerdict(BaseModel):
    decision: Literal["BUY", "BLOCK"]
    category: Category
    evidence_id: str
    quote: str
    reasoning: str
    raw_model: str = ""  # stamped client-side by the LLM client

    @field_validator("reasoning")
    @classmethod
    def _said_something(cls, value: str) -> str:
        if len(value.strip()) < 4:
            raise ValueError("reasoning must be a sentence")
        return value.strip()


FILINGS_SCHEMA = {
    "name": "filings_check_v1",
    "strict": True,
    "schema": {
        "type": "object",
        "properties": {
            "decision": {"type": "string", "enum": ["BUY", "BLOCK"]},
            "category": {"type": "string", "enum": ["none", *CATEGORIES]},
            "evidence_id": {"type": "string"},
            "quote": {"type": "string"},
            "reasoning": {"type": "string"},
        },
        "required": ["decision", "category", "evidence_id", "quote", "reasoning"],
        "additionalProperties": False,
    },
}
