"""Focused tests for the LLM-upgrade gaps called out in the review doc that earlier tests do not cover:

* first call: the one-shot LLM retry on parse/validation failure (and that transport/dead-model failures are not retried)
* cross: both new indexes exist on fresh and pre-existing databases"""

import json
import sqlite3
from types import SimpleNamespace

import pytest
from sqlalchemy import select

from src.agents.base import LEAD
from src.agents.rule import mechanical_action
from src.config import Settings
from src.data.indicators import Snapshot
from src.database import DecisionRecord, make_session_factory
from src.engine.risk_engine import Portfolio
from src.llm import RETRY_HINT, AgentSignal, LLMClient, LLMUnavailable
from src.ops.replay import replay
from src.pipeline import TradingPipeline
from src.versions import VERSIONS
from tests.test_llm_and_pipeline import FakeBroker, StubAgent

SNAP = Snapshot("AAPL", 100.0, 98.0, 95.0, 60.0, 1000)

SNAP_RSI45 = Snapshot("AAPL", 100.0, 98.0, 95.0, 45.0, 1000)
DOWN = Snapshot("AAPL", 90.0, 92.0, 95.0, 55.0, 1000)  # price below MA50, MA50 below MA200


def _completion(text):
    return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=text))])


class RetryClient:
    """First call per model is 'on_fail', every later call is 'on_retry'; records messages for inspection."""

    def __init__(self, on_fail, on_retry):
        self.calls = []
        self.on_fail, self.on_retry = on_fail, on_retry
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, model, **kw):
        self.calls.append((model, kw))
        used_up = sum(1 for m, _ in self.calls if m == model) > 1
        return _completion(self.on_retry if used_up else self.on_fail)


def _ask_one(fail_content, retry_content, model="a"):
    client = RetryClient(fail_content, retry_content)
    llm = LLMClient([model], client=client)
    sig = llm.signal("p")
    return sig, client.calls


# ------------------------------------------------------------------ chain-of-thought: retry-once, and where retry does NOT apply
def test_unparseable_json_is_retried_once_then_used():
    sig, calls = _ask_one("not json", json.dumps({"action": "BUY", "confidence": 0.8, "reasoning": "ok"}))
    assert sig.action == "BUY" and len(calls) == 2  # one retry, never more
    assert RETRY_HINT.split(" ")[0] in calls[1][1]["messages"][-1]["content"]


def test_validation_failure_is_retried_once_then_used():
    # Valid JSON that fails the AgentSignal schema (action outside the enum): also a retry, not a model skip.
    sig, calls = _ask_one(
        json.dumps({"action": "TO THE MOON", "confidence": 0.8, "reasoning": "r"}),
        json.dumps({"action": "SELL", "confidence": 0.4, "reasoning": "down"}),
    )
    assert sig.action == "SELL" and len(calls) == 2


def test_two_bad_answers_fail_the_model_and_raise():
    client = RetryClient("broken", "also broken")
    with pytest.raises(LLMUnavailable):
        LLMClient(["a"], client=client).signal("p")
    assert len(client.calls) == 2  # retried exactly once, then given up


def test_transient_errors_are_retried_then_the_next_model_and_missing_models_are_skipped():
    import httpx
    import openai

    class NoRetryClient:
        def __init__(self, behaviour):
            self.calls = []
            self.behaviour = behaviour
            self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

        def _create(self, model, **kw):
            self.calls.append(model)
            raise self.behaviour

    api = NoRetryClient(openai.APIConnectionError(request=httpx.Request("POST", "http://x")))
    with pytest.raises(LLMUnavailable):
        LLMClient(["a", "b"], client=api).signal("p")
    assert api.calls == ["a"] * 3 + ["b"] * 3  # transient: the first try plus two backed-off retries, then the next model

    gone = NoRetryClient(
        openai.NotFoundError("gone", response=httpx.Response(404, request=httpx.Request("POST", "http://x")), body=None)
    )
    llm = LLMClient(["a"], client=gone)
    with pytest.raises(LLMUnavailable):
        llm.signal("p")
    assert gone.calls == ["a"]  # a missing model is skipped, never retried
    assert "a" in llm.dead  # and skipped for the rest of this session


# ------------------------------------------------------------------ cross: setting + database indexes
def _index_names(path):
    con = sqlite3.connect(path)
    names = {r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type='index'")}
    con.close()
    return names


def test_indexes_are_created_for_fresh_and_pre_existing_databases(tmp_path):
    fresh = tmp_path / "fresh.db"
    make_session_factory(f"sqlite:///{fresh}")
    for idx in ("ix_decisions_confluence", "ix_decisions_raw_model"):
        assert idx in _index_names(fresh)

    old = tmp_path / "old.db"
    con = sqlite3.connect(old)
    con.execute("""CREATE TABLE decisions (id INTEGER PRIMARY KEY, created_at DATETIME, symbol VARCHAR(16), price FLOAT,
        technical_action VARCHAR(8) NOT NULL, technical_confidence FLOAT NOT NULL, sentiment_action VARCHAR(8),
        sentiment_confidence FLOAT, final_action VARCHAR(8), final_confidence FLOAT, reasoning TEXT,
        risk_approved BOOLEAN, risk_quantity INTEGER, risk_reason TEXT, confluence_score FLOAT)""")
    con.commit()
    con.close()
    make_session_factory(f"sqlite:///{old}")  # upgrades the table and must add the indexes too
    assert "ix_decisions_confluence" in _index_names(old)
    assert "ix_decisions_raw_model" in _index_names(old)


# ------------------------------------------------------------------ AI accountability: the mechanical baseline + who answered
def test_mechanical_action_captures_the_filter_rule():
    assert mechanical_action(SNAP) == "BUY"  # price > MA50 > MA200, RSI 60
    assert mechanical_action(SNAP_RSI45) == "BUY"  # sub-70 RSI is still a BUY
    assert mechanical_action(DOWN) == "HOLD"  # trend broken
    overbought = Snapshot("AAPL", 100.0, 98.0, 95.0, 72.0, 1000)
    assert mechanical_action(overbought) == "HOLD"


def test_pipeline_persists_raw_model_rule_alignment_and_falsification(tmp_path):
    sessions = make_session_factory(f"sqlite:///{tmp_path / 'a.db'}")
    sig = AgentSignal(
        action="BUY",
        confidence=0.6,
        reasoning="r",
        details={
            "raw_model": "deepseek/deepseek-r1",
            "rule_alignment": "deviate",
            "falsification": "a close below 98 breaks MA50 support",
            "edge_confidence": 0.5,
            "confluence_score": 7,
            "risks": ["x"],
            "reasoning_chain": {"trend": "t", "overbought": "o", "volume": "v"},
        },
    )
    pipe = TradingPipeline(
        Settings(watchlist=("AAPL",), dry_run=True),
        [StubAgent(lambda s: sig, "technical", LEAD)],
        FakeBroker(Portfolio(100_000.0, 100_000.0, {}, {}, 100_000.0)),
        sessions,
        lambda sym: SNAP,
    )
    pipe.run_once()
    with sessions() as s:
        row = s.scalar(select(DecisionRecord))
    assert row.raw_model == "deepseek/deepseek-r1"
    assert row.rule_alignment == "deviate"
    assert row.falsification == "a close below 98 breaks MA50 support"


# ------------------------------------------------------------------ version stamps (attribution without guessing)
def test_version_columns_are_added_to_pre_existing_databases(tmp_path):
    old = tmp_path / "versioned.db"
    con = sqlite3.connect(old)
    con.execute("""CREATE TABLE decisions (id INTEGER PRIMARY KEY, created_at DATETIME, symbol VARCHAR(16), price FLOAT,
        final_action VARCHAR(8), final_confidence FLOAT, reasoning TEXT, risk_approved BOOLEAN,
        risk_quantity INTEGER, risk_reason TEXT, confluence_score FLOAT)""")
    con.commit()
    con.close()
    make_session_factory(f"sqlite:///{old}")
    con = sqlite3.connect(old)
    columns = {r[1] for r in con.execute("PRAGMA table_info(decisions)")}
    con.close()
    assert {"prompt_version", "feature_version", "strategy_version", "universe_size"} <= columns


def test_pipeline_stamps_versions_and_replay_exposes_them(tmp_path):
    sessions = make_session_factory(f"sqlite:///{tmp_path / 'v.db'}")
    sig = AgentSignal(action="HOLD", confidence=0.6, reasoning="r")
    pipe = TradingPipeline(
        Settings(watchlist=("AAPL",), dry_run=True),
        [StubAgent(lambda s: sig, "technical", LEAD)],
        FakeBroker(Portfolio(100_000.0, 100_000.0, {}, {}, 100_000.0)),
        sessions,
        lambda sym: SNAP,
    )
    pipe.run_once()
    with sessions() as s:
        row = s.scalar(select(DecisionRecord))
    assert row.prompt_version == VERSIONS["prompt"]
    assert row.feature_version == VERSIONS["feature"]
    assert row.strategy_version == VERSIONS["strategy"]
    assert replay(row).versions == {
        "strategy": VERSIONS["strategy"],
        "prompt": VERSIONS["prompt"],
        "feature": VERSIONS["feature"],
    }


def test_pipeline_stamps_the_per_decision_universe_size(tmp_path):
    sessions = make_session_factory(f"sqlite:///{tmp_path / 'u.db'}")
    sig = AgentSignal(action="HOLD", confidence=0.6, reasoning="r")
    pipe = TradingPipeline(
        Settings(watchlist=("AAPL", "MSFT"), dry_run=True),
        [StubAgent(lambda s: sig, "technical", LEAD)],
        FakeBroker(Portfolio(100_000.0, 100_000.0, {}, {}, 100_000.0)),
        sessions,
        lambda sym: SNAP,
    )
    pipe.run_once()
    with sessions() as s:
        rows = s.scalars(select(DecisionRecord)).all()
    assert [r.universe_size for r in rows] == [2, 2]  # one snapshot per decision, taken at decision time


# ------------------------------------------------------------------ the survivorship-free research universe (A1c)
