"""swing-v8's AI: the rule decides, the AI may only block a rule BUY with a cited, quoted, repeated reason."""

from datetime import datetime, timedelta, timezone

from src.agents.base import AgentContext
from src.agents.filings.agent import FilingsAgent
from src.agents.filings.evidence import Evidence, good_news, quote_found, recent_filings
from src.agents.filings.schemas import FilingsVerdict
from src.data.indicators import Snapshot
from src.database import NewsFilingRecord, make_session_factory
from src.engine.enums import Action
from src.llm import LLMUnavailable

NOW = datetime(2026, 12, 8, 6, 0, tzinfo=timezone.utc)
BUY_SNAP = Snapshot("ABC", 250.0, 240.0, 220.0, 58.0, 1000)  # above MA50, MA50 > MA200, RSI 58: the rule's BUY
HOLD_SNAP = Snapshot("ABC", 200.0, 240.0, 220.0, 58.0, 1000)  # below MA50: the rule's HOLD
AUDIT = "subject: Resignation of statutory auditor citing concerns over related party transactions | summary: auditor quit"


def news(tmp_path, *rows):
    sessions = make_session_factory(f"sqlite:///{tmp_path / 'news.db'}")
    with sessions() as s:
        for i, (days_ago, subject, direction) in enumerate(rows):
            s.add(
                NewsFilingRecord(
                    key=f"k{i}", source="NSE", symbol="ABC", company="ABC Ltd", subject=subject, link="x",
                    published=NOW - timedelta(days=days_ago), session="2026-12-08", label_status="LABELLED",
                    event_type="management_change", direction=direction, ai_reason="auditor quit", system_version="t",
                )
            )  # fmt: skip
        s.commit()
    return sessions


class Script:
    """An LLM that answers from a list, recording each prompt; an exception in the list is raised."""

    def __init__(self, *answers):
        self.answers, self.prompts = list(answers), []

    def structured_call(self, prompt, model_class, schema, **kw):
        self.prompts.append(prompt)
        a = self.answers.pop(0)
        if isinstance(a, Exception):
            raise a
        return FilingsVerdict(**a, raw_model="m")


BLOCK = dict(
    decision="BLOCK",
    category="fraud_governance",
    evidence_id="F1",
    quote="resignation of statutory auditor",
    reasoning="auditor quit",
)
BUY = dict(decision="BUY", category="none", evidence_id="none", quote="none", reasoning="nothing material")


def run(
    tmp_path,
    llm,
    snap=BUY_SNAP,
    rows=((2, "Resignation of statutory auditor citing concerns over related party transactions", "down"),),
):
    agent = FilingsAgent(llm, news(tmp_path, *rows), now_fn=lambda: NOW)
    return agent.analyze(AgentContext("ABC", snap))


def test_a_rule_hold_is_a_hold_and_the_ai_is_not_asked(tmp_path):
    llm = Script()
    sig = run(tmp_path, llm, snap=HOLD_SNAP)
    assert sig.action == Action.HOLD and llm.prompts == [] and sig.details.tier == "rule"


def test_a_rule_buy_with_nothing_published_is_bought_without_asking(tmp_path):
    llm = Script()
    sig = run(tmp_path, llm, rows=())
    assert sig.action == Action.BUY and llm.prompts == [] and sig.confidence == 0.75


def test_a_cited_quoted_block_repeated_twice_turns_the_buy_into_a_hold(tmp_path):
    llm = Script(BLOCK, BLOCK)
    sig = run(tmp_path, llm)
    assert sig.action == Action.HOLD and len(llm.prompts) == 2
    assert (sig.details.block_category, sig.details.block_evidence) == ("fraud_governance", "F1")
    assert "[F1]" in llm.prompts[0] and "related party" in llm.prompts[0]


def test_a_block_whose_quote_is_not_in_the_item_is_ignored(tmp_path):
    llm = Script({**BLOCK, "quote": "the company admitted to fraud"})
    sig = run(tmp_path, llm)
    assert sig.action == Action.BUY and "quote is not in F1" in sig.details.block_rejected and len(llm.prompts) == 1


def test_a_block_citing_an_item_that_was_not_shown_is_ignored(tmp_path):
    sig = run(tmp_path, Script({**BLOCK, "evidence_id": "F7"}))
    assert sig.action == Action.BUY and "not one of the items" in sig.details.block_rejected


def test_a_block_the_second_ask_does_not_repeat_is_ignored(tmp_path):
    sig = run(tmp_path, Script(BLOCK, BUY))
    assert sig.action == Action.BUY and "did not repeat" in sig.details.block_rejected


def test_when_the_ai_is_down_the_rule_buy_stands_and_the_outage_is_marked(tmp_path):
    sig = run(tmp_path, Script(LLMUnavailable("every model failed")))
    assert sig.action == Action.BUY and sig.details.ai_failed and not sig.degraded
    assert sig.details.ai_error == "every model failed"


def test_filings_older_than_30_days_are_not_shown(tmp_path):
    sessions = news(tmp_path, (40, "old notice about something", "down"), (3, "new notice", "up"))
    items = recent_filings(sessions, "ABC", NOW)
    assert [e.id for e in items] == ["F1"] and "new notice" in items[0].text and good_news(items) == ["F1"]


def test_a_quote_must_be_long_enough_and_inside_the_item():
    item = Evidence("F1", "2026-12-01", "results", "down", AUDIT)
    assert quote_found("Resignation of  statutory AUDITOR", item)
    assert not quote_found("auditor", item)  # too short to mean anything
    assert not quote_found("resignation of the managing director", item)


def test_a_block_whose_item_is_not_the_kind_its_reason_needs_is_ignored(tmp_path):
    # the dry run's false block: a fund raise called a "pending corporate event"
    raise_funds = "Raising of funds for an aggregate amount of up to 1,800 crores through a qualified institutions placement"
    llm = Script(
        dict(
            decision="BLOCK",
            category="pending_corporate_event",
            evidence_id="F1",
            quote="raising of funds for an aggregate",
            reasoning="dilution",
        )
    )
    sig = run(tmp_path, llm, rows=((2, raise_funds, "none"),))
    assert sig.action == Action.BUY and "not the kind of item pending_corporate_event needs" in sig.details.block_rejected


def test_a_profit_fall_must_cite_a_results_filing_read_as_bad_news():
    from src.agents.filings.evidence import reason_fits

    bad = Evidence("F1", "2026-12-01", "results", "down", "subject: results | summary: net profit fell 45% year on year")
    good = Evidence("F2", "2026-12-01", "results", "up", "subject: results | summary: net profit rose 30%")
    other = Evidence("F3", "2026-12-01", "order_win", "down", "subject: order | summary: profit impact of a lost order")
    assert reason_fits("profit_fall", bad) and not reason_fits("profit_fall", good) and not reason_fits("profit_fall", other)
    assert not reason_fits("broker_sell", bad) and reason_fits(
        "broker_sell", Evidence("H", "2026-12-01", "house call", "down", "SELL call")
    )


def _pipeline_with(tmp_path, llm):
    from src.config import Settings
    from src.engine.risk_engine import Portfolio
    from src.pipeline import TradingPipeline
    from tests.test_llm_and_pipeline import FakeBroker

    agent = FilingsAgent(
        llm,
        news(tmp_path, (2, "Resignation of statutory auditor citing concerns over related party transactions", "down")),
        now_fn=lambda: NOW,
    )
    sessions = make_session_factory(f"sqlite:///{tmp_path / 't.db'}")
    pipe = TradingPipeline(
        Settings(watchlist=("ABC",), dry_run=True), [agent], FakeBroker(Portfolio(100_000.0, 100_000.0, {}, {}, 100_000.0)), sessions,
        lambda sym: BUY_SNAP,
    )  # fmt: skip
    return pipe, sessions


def test_a_block_and_a_refused_block_go_through_the_pipeline_and_are_recorded(tmp_path):
    from sqlalchemy import select

    from src.database import DecisionRecord

    pipe, sessions = _pipeline_with(tmp_path, Script(BLOCK, BLOCK))
    [result] = pipe.run_once()
    assert result.action == Action.HOLD
    with sessions() as s:
        row = s.scalar(select(DecisionRecord))
    assert row.adjustment_reason == "filings check blocked: fraud_governance (F1)" and row.rule_alignment == "deviate"
    assert row.prompt_version == "filings-v1" and row.strategy_version == "swing-v8"

    (tmp_path / "b").mkdir()
    pipe, sessions = _pipeline_with(tmp_path / "b", Script({**BLOCK, "quote": "made up words not in it"}))
    [result] = pipe.run_once()
    assert result.action == Action.BUY
    with sessions() as s:
        assert s.scalar(select(DecisionRecord.adjustment_reason)).startswith("filings check: block not accepted")
