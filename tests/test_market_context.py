"""The market context provider (the regime checks' Nifty / VIX series), the snapshot's momentum fields, and stored AI
signals from older versions still loading. (Split from the removed analyst AI's tests, 2026-12-08.)"""

from datetime import date

import pandas as pd
import pytest

from src.data.indicators import Snapshot, build_snapshot
from src.data.market_context import MarketContextProvider
from src.llm import AgentSignal

SNAP = Snapshot("AAPL", 100.0, 98.0, 95.0, 60.0, 1000, momentum_12_1=0.85)


# ------------------------------------------------------------------ market context provider
def _series(n_points, start_value, step):
    idx = pd.date_range(end=date(2026, 9, 18), periods=n_points, freq="B")
    return pd.Series([start_value + i * step for i in range(n_points)], index=idx)


NIFTY = _series(400, 100.0, 0.5)
VIX = _series(252, 12.0, 0.02)


def test_provider_builds_context_and_fetches_index_once(tmp_path):
    calls = []

    def download(tickers, start, end):
        calls.append(tickers[0])
        return pd.DataFrame({"Close": NIFTY if tickers[0] == "^NSEI" else VIX})

    p = MarketContextProvider(cache_dir=tmp_path, download=download, today=lambda: date(2026, 9, 21))
    snap = Snapshot("AAPL", 100.0, 98.0, 95.0, 60.0, 1000, momentum_6m=0.10)
    m1, m2 = p.context("AAPL", snap), p.context("TCS", snap)
    assert m1 is not None and m2 == m1
    assert m1.index_above_ma200 is True and m1.index_rsi >= 90
    assert m1.vix == pytest.approx(float(VIX.iloc[-1])) and m1.vix_percentile == pytest.approx(1.0)
    assert m1.vs_index_6m == pytest.approx(0.10 - (float(NIFTY.iloc[-1]) / float(NIFTY.iloc[-127]) - 1))
    assert calls.count("^NSEI") == 1 and calls.count("^INDIAVIX") == 1


def test_provider_returns_none_when_index_unavailable(tmp_path):
    def download(tickers, start, end):
        raise RuntimeError("no index data")

    p = MarketContextProvider(cache_dir=tmp_path, download=download, today=lambda: date(2026, 9, 21))
    assert p.context("AAPL", SNAP) is None


def test_snapshot_computes_six_month_and_twelve_minus_one_month_momentum():
    closes = [float(i) for i in range(1, 301)]
    s = build_snapshot("X", pd.DataFrame({"Close": closes, "Volume": [1000.0] * 300}))
    assert s.momentum_6m == pytest.approx(300.0 / 174.0 - 1)
    assert s.momentum_12_1 == pytest.approx(closes[-22] / closes[-253] - 1)  # the scanner's formula
    short = build_snapshot("X", pd.DataFrame({"Close": closes[:250], "Volume": [1000.0] * 250}))
    assert short.momentum_12_1 is None  # under a year of bars: not guessed


def test_a_stored_signal_from_before_this_change_still_loads():
    old = {
        "action": "BUY",
        "confidence": 0.7,
        "reasoning": "r",
        "details": {
            "tier": "cot",
            "pattern_id": "P>MA50+MA50>MA200|RSI60",
            "learning": {"adjusted_action": "BUY"},
            "context": {"regime": "bull"},
            "reasoning_chain": {"trend": "t", "overbought": "o", "volume": "v"},
        },
    }
    signal = AgentSignal(**old)
    assert signal.details.reasoning_chain.company is None and signal.details.tier == "cot"


def test_the_market_data_cache_goes_where_market_cache_dir_says(tmp_path, monkeypatch):
    """The bot user cannot write to /app in the container; the cache must follow MARKET_CACHE_DIR (the /data volume)."""
    monkeypatch.setenv("MARKET_CACHE_DIR", str(tmp_path / "cache"))

    def download(tickers, start, end):
        return pd.DataFrame({"Close": NIFTY if tickers[0] == "^NSEI" else VIX})

    p = MarketContextProvider(download=download, today=lambda: date(2026, 9, 21))
    assert p.context("AAPL", SNAP) is not None
    assert (tmp_path / "cache").is_dir() and any((tmp_path / "cache").iterdir())


def test_the_docker_image_point_the_market_cache_at_the_writable_data_volume():
    from pathlib import Path

    for name in ("Dockerfile",):
        assert "ENV MARKET_CACHE_DIR=/data/cache" in Path(name).read_text(encoding="utf-8"), name
