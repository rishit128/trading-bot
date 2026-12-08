"""The price rule's verdict on one stock: the call the swing bot acts on (swing-v8) and the AI may only block."""

from src.data.market_pulse import HOT_MAX_RSI
from src.engine.enums import Action
from src.engine.rules import above_ma50, rule_verdict


def _surging(s, pulse) -> bool:
    """A stock of a surging sector (market pulse) that is still above its 50-day average and not extreme."""
    return pulse is not None and above_ma50(s.price, s.ma50) and s.rsi < HOT_MAX_RSI


def mechanical_action(s, pulse=None) -> Action:
    """BUY only when price is above MA50, MAs are stacked (MA50 > MA200) and RSI(14) is below 70; otherwise HOLD. A stock of a
    surging sector (market pulse) is also a BUY while it stays above MA50 with RSI(14) below the pulse's own line."""
    if _surging(s, pulse):
        return Action.BUY
    return rule_verdict(s.price, s.ma50, s.ma200, s.rsi)
