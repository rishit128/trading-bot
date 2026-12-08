"""The swing AI's one question, as sent. Pure text; a change here means bumping PROMPT_VERSION in src/versions.py."""

from typing import List

from src.agents.filings.evidence import Evidence

CATEGORIES = {
    "fraud_governance": "fraud, forensic or audit findings, an auditor resigning or qualifying the accounts, a default on debt",
    "regulator_action": "an order or investigation by SEBI, the exchange, RBI, a tax authority or a court that hurts the business",
    "promoter_selling_or_pledge": "promoters or the parent selling a material stake, or pledging / invoking pledged shares",
    "profit_fall": "results in which profit fell sharply (about 25% or more year on year) or turned into a loss",
    "broker_sell": "the broker's research call on the stock is a SELL, or its BUY call hit the stop-loss",
    "pending_corporate_event": "a pending delisting, demerger, open offer or share swap that changes what a buyer gets",
}


def filings_prompt(symbol: str, items: List[Evidence]) -> str:
    listing = "\n".join(e.line() for e in items)
    reasons = "\n".join(f"- {k}: {v}" for k, v in CATEGORIES.items())
    return (
        f"A momentum strategy for Indian stocks is about to buy {symbol}. Its price rules already chose it; you are not "
        "asked about the chart, the valuation or the market. You are the last check on what the company and the broker have "
        "published. Here is everything published on it in the last 30 days, newest first (ids in brackets):\n"
        f"{listing}\n\n"
        "Answer BLOCK only if one item shows one of these reasons:\n"
        f"{reasons}\n"
        "Otherwise answer BUY. Routine notices, meetings, investor calls, orders, fund raising (QIP, preferential or rights "
        "issues, bonds), acquisitions by the company, good results, and news that is only uncertain are not reasons. When you BLOCK: category is the reason's name, evidence_id the item's id, and quote "
        "words copied exactly from that item (at least a few words, as written there) that show the reason. When you answer "
        'BUY: category, evidence_id and quote are "none". reasoning: one sentence.'
    )
