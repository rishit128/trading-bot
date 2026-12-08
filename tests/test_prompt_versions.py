"""The prompt text is versioned (`PROMPT_VERSION`, stored on every decision). Changing the wording without bumping the
version would make two different prompts share a label and break attribution ("why did behaviour change on that date?").
This test fingerprints the swing AI's prompt and JSON schema; if it fails after you edited src/agents/filings/, bump
PROMPT_VERSION in src/versions.py and record the new fingerprint here in the same commit. (The analyst prompts,
technical-v10..v13, were removed with that AI on 2026-12-08; git history has them.)"""

import hashlib
import json

from src.agents.filings.evidence import Evidence
from src.agents.filings.prompts import filings_prompt
from src.agents.filings.schemas import FILINGS_SCHEMA
from src.agents.rule import mechanical_action
from src.data.indicators import Snapshot
from src.data.market_pulse import HotStock
from src.versions import PROMPT_VERSION

FINGERPRINTS = {
    "filings-v1": "6ae07881a2e486bd031779194ecac2d041a2a163457b48c72d0c30c00bd9135f",
}

PULSE = HotStock("UP", "Information Technology", 6, 0.11, 0.13, 0.09)


def filings_fingerprint() -> str:
    items = [
        Evidence("F1", "2026-12-01", "results", "down", "subject: Outcome of board meeting | summary: profit fell 40%"),
        Evidence("H", "2026-11-20", "house call", "up", "the broker's research desk published a Swing Trade BUY call"),
    ]
    out = {"schema": json.dumps(FILINGS_SCHEMA, sort_keys=True), "prompt": filings_prompt("UP", items)}
    return hashlib.sha256(json.dumps(out, sort_keys=True).encode()).hexdigest()


def test_the_prompt_text_matches_the_recorded_version():
    assert PROMPT_VERSION in FINGERPRINTS, f"record the fingerprint of {PROMPT_VERSION} in FINGERPRINTS"
    assert filings_fingerprint() == FINGERPRINTS[PROMPT_VERSION], (
        "the filings prompt or schema changed but PROMPT_VERSION did not: bump src/versions.py PROMPT_VERSION and add the "
        f"new fingerprint ({filings_fingerprint()}) to FINGERPRINTS"
    )


def test_a_surging_sector_stock_above_its_50_day_average_is_a_mechanical_buy():
    s = Snapshot("UP", 250.0, 240.0, 260.0, 74.0, 1000)  # MA50 below MA200, RSI 74: the long-term filter says HOLD
    assert str(mechanical_action(s)) != str(mechanical_action(s, PULSE))
    broken = Snapshot("UP", 230.0, 240.0, 260.0, 55.0, 1000)  # below MA50: the pulse does not make it a buy
    assert mechanical_action(broken, PULSE) == mechanical_action(broken)
    stretched = Snapshot("UP", 250.0, 240.0, 260.0, 85.0, 1000)  # RSI past the pulse's own line
    assert mechanical_action(stretched, PULSE) == mechanical_action(stretched)
