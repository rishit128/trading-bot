"""What the swing AI may read about a stock, and the checks on what it says about it. No model here: pure reads and checks.

Evidence is the stock's exchange filings of the last LOOKBACK_DAYS, as the news account's filing watcher stored and labelled
them (news.db `news_filings`: the exchange's subject line, and the labelling AI's event type, direction, key numbers and
one-line reason), plus the broker's research call on it. Each item gets an id (F1.., H) that the model must cite, and a
block is accepted only if its quote really is in the cited item (`quote_found`), so the model cannot block on something it
made up or on a number nobody published."""

import json
import re
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta, timezone
from typing import Any, Callable, List, Optional

from sqlalchemy import select

from src.database import NewsFilingRecord

LOOKBACK_DAYS = 30
MAX_ITEMS = 15  # newest first; a stock with more filings than this is mostly routine notices
MIN_QUOTE = 12  # characters: a shorter "quote" ("loss", "SEBI") would match almost any filing


@dataclass(frozen=True)
class Evidence:
    """One item the model is shown. `text` is everything a quote may come from."""

    id: str
    date: str  # YYYY-MM-DD (IST for a filing)
    kind: str  # the filing's labelled event type, or "house call"
    direction: Optional[str]  # up | down | none (as the news labeller read it), None when not labelled
    text: str

    def line(self) -> str:
        direction = f", read as {self.direction}" if self.direction else ""
        return f"[{self.id}] {self.date} {self.kind}{direction}: {self.text}"


def _filing_text(r: NewsFilingRecord) -> str:
    parts = [f"subject: {r.subject.strip()}"]
    if r.ai_reason:
        parts.append(f"summary: {r.ai_reason.strip()}")
    if r.numbers_json:
        try:
            numbers = {k: v for k, v in json.loads(r.numbers_json).items() if v is not None}
        except ValueError:
            numbers = {}
        if numbers:
            parts.append("numbers: " + ", ".join(f"{k} {v}" for k, v in numbers.items()))
    return " | ".join(parts)


def recent_filings(sessions, symbol: str, now: Optional[datetime] = None) -> List[Evidence]:
    """The stock's filings published in the last LOOKBACK_DAYS up to `now`, newest first (at most MAX_ITEMS)."""
    now = now or datetime.now(timezone.utc)
    since = (now - timedelta(days=LOOKBACK_DAYS)).astimezone(timezone.utc).replace(tzinfo=None)
    until = now.astimezone(timezone.utc).replace(tzinfo=None)
    with sessions() as s:
        rows = list(
            s.scalars(
                select(NewsFilingRecord)
                .where(
                    NewsFilingRecord.symbol == symbol,
                    NewsFilingRecord.published >= since,
                    NewsFilingRecord.published <= until,
                )
                .order_by(NewsFilingRecord.published.desc())
                .limit(MAX_ITEMS)
            )
        )
    out = []
    for i, r in enumerate(rows, 1):
        published = r.published if r.published.tzinfo else r.published.replace(tzinfo=timezone.utc)
        kind = r.event_type or ("routine" if r.label_status == "ROUTINE" else "not labelled")
        out.append(
            Evidence(
                f"F{i}",
                published.astimezone(timezone(timedelta(hours=5, minutes=30))).date().isoformat(),
                kind,
                r.direction,
                _filing_text(r),
            )
        )
    return out


def house_evidence(call, line: Callable[[Any], str]) -> Optional[Evidence]:
    """The broker's research call as one evidence item (id H), or None when there is none."""
    if call is None:
        return None
    direction = "down" if str(getattr(call, "side", "")).upper() == "SELL" else "up"
    return Evidence("H", call.published.date().isoformat(), "house call", direction, line(call))


def good_news(items: List[Evidence]) -> List[str]:
    """The ids of filings the news labeller read as good news ("up"). Record only (STRATEGY.md, 2026-12-08): the lead was
    +8.6% against +3.1% over 20 sessions for rule BUYs with and without one, on 11 stocks; it ranks nothing until tested."""
    return [e.id for e in items if e.id.startswith("F") and e.direction == "up"]


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[\"'`]", "", text)).strip().lower()


def quote_found(quote: str, item: Optional[Evidence]) -> bool:
    """True when `quote` (at least MIN_QUOTE characters, quotes and spacing ignored) appears in the cited item."""
    q = _norm(quote or "")
    return item is not None and len(q) >= MIN_QUOTE and q in _norm(item.text)


# A block is accepted only if the cited item carries one of its reason's words, so the model cannot stretch a reason to an item
# it does not describe (on the dry run of 2026-12-08 it called a Rs 1,800 crore fund raise a "pending corporate event").
REASON_WORDS = {
    "fraud_governance": ("fraud", "forensic", "auditor", "audit qualification", "qualified opinion", "default", "misappropriat",
                         "whistle", "irregular"),
    "regulator_action": ("sebi", "rbi", "exchange", "show cause", "penalty", "investigation", "court", "tribunal", "nclt",
                         "income tax", "gst", "enforcement", "ban", "suspend"),
    "promoter_selling_or_pledge": ("promoter", "pledge", "encumbr", "offer for sale", "stake sale", "sale of stake", "sold"),
    "profit_fall": ("profit", "loss", "pat", "earnings", "ebitda"),
    "broker_sell": ("sell", "stop"),
    "pending_corporate_event": ("delist", "demerg", "open offer", "swap", "scheme of arrangement", "amalgamation", "merger"),
}  # fmt: skip


def reason_fits(category: str, item: Optional[Evidence]) -> bool:
    """True when the cited item is the kind its reason needs: its words appear in it, a profit fall is a results filing read
    as bad news, and a broker reason is the broker call (H)."""
    if item is None or category not in REASON_WORDS:
        return False
    if category == "broker_sell":
        return item.id == "H" and item.direction == "down"
    if category == "profit_fall" and not (item.kind == "results" and item.direction == "down"):
        return False
    text = item.text.lower()
    return any(word in text for word in REASON_WORDS[category])


def as_json(items: List[Evidence]) -> List[dict]:
    return [asdict(e) for e in items]
