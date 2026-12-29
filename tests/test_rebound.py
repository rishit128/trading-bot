"""Confirmed Rebound tests use an isolated paper database and no external data."""

import json

import pandas as pd
import pytest
from sqlalchemy import select

from src.app import rebound
from src.database import ControlFlag, PaperAccountRecord, PaperPositionRecord, PaperTradeRecord, make_session_factory
from src.engine.rebound_signal import liquid_peers, setup


def signal():
    days = pd.bdate_range(end=rebound.ACTIVATION, periods=270)
    market = pd.Series(100.0, index=days)
    market.iloc[-2:] = [96.0, 98.0]
    vix = pd.Series(14.0, index=days)
    vix.iloc[-2] = 22.0
    return market, vix


def test_prior_vix_only():
    market, vix = signal()
    assert setup(market, vix)
    vix.iloc[-2:] = [10.0, 50.0]
    assert not setup(market, vix)
    with pytest.raises(RuntimeError):
        setup(market, vix.drop(market.index[-2]))


def test_liquid_peers():
    market, _ = signal()
    market = market.tail(20)
    sectors = {f"{prefix}{n}": str(n) for prefix in "AB" for n in range(251)}
    prices = pd.DataFrame(100.0, index=market.index, columns=sorted(sectors))
    prices.loc[market.index[-2], ["A0", "A1", "A2", "A3"]] = [80.0, 85.0, 90.0, 75.0]
    prices.iloc[-1] = 101.0
    volume = prices * 0 + 200_000_000
    volume[["B3", "B4"]] = 110_000_000
    assert liquid_peers(prices, prices, volume, sectors, market) == ["B0", "B1", "B2"]


@pytest.mark.parametrize("confirm", [True, False])
def test_paper_lifecycle(tmp_path, monkeypatch, confirm):
    market, vix = signal()
    extra = pd.bdate_range(start=market.index[-1], periods=4)[1:]
    vix = vix.reindex(vix.index.union(extra), fill_value=10.0)
    market = pd.concat([market, pd.Series([99.0 if confirm else 97.0, 100.0, 101.0], index=extra)])
    sessions = make_session_factory(f"sqlite:///{tmp_path / 'paper.db'}")
    monkeypatch.setattr(rebound, "liquid_peers", lambda *args: ["AAA", "BBB", "CCC"])

    class Feed:
        def panels(self, *args):
            return ()

        def bars(self, s, day):
            assert day in extra[1:]
            return pd.DataFrame({"Open": [100.0 if day == extra[1] else 90.0], "Close": [94.0]}, index=[day])

    def run(day):
        rebound.update(market.loc[:day], vix, {}, sessions, Feed())

    run(extra[0])
    with sessions() as db:
        state = json.loads(db.get(ControlFlag, rebound.STATE_KEY).value)
        assert bool(state["pending"]) == confirm
        assert not list(db.scalars(select(PaperPositionRecord)))
    run(extra[1])
    run(extra[1])
    with sessions() as db:
        assert len(list(db.scalars(select(PaperPositionRecord)))) == (3 if confirm else 0)
    run(extra[2])
    run(extra[2])
    with sessions() as db:
        trades = list(db.scalars(select(PaperTradeRecord)))
        assert len(trades) == (3 if confirm else 0)
        assert all(t.reason == "BASKET_STOP" and t.exit_price < 90 for t in trades)
        assert db.get(PaperAccountRecord, 1).cash == pytest.approx(25000 + sum(t.net_pnl for t in trades))
