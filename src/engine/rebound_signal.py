"""The frozen Market Rebound screen shared by research and paper trading."""

import numpy as np


def market_events(market):
    return market.pct_change(5, fill_method=None).shift().le(-0.05) & market.pct_change(fill_method=None).ge(0.01)


def select_baskets(raw, close, turnover, sectors, start, *, events=None):
    symbols = [s for s in close if sectors.get(s)]
    days = close.index
    market = close.NIFTYBEES
    history = close[symbols].pct_change(5, fill_method=None).shift()
    bounce = close[symbols].pct_change(fill_method=None)
    liquid = turnover[symbols].rolling(20).median() >= 100_000_000
    if events is None:
        events = market_events(market)
    picks = {}
    for i in np.flatnonzero(events & (days >= start)):
        day = days[i]
        eligible = liquid.loc[day] & bounce.loc[day].gt(0) & history.loc[day].notna()
        eligible &= raw.loc[day, symbols].between(50, 6000)
        ranking = history.loc[day, eligible[eligible].index].sort_values()
        groups, pairs = set(), []
        for symbol, gain in ranking.items():
            sector = sectors[symbol]
            if gain > -0.05 or sector in groups:
                continue
            peers = [s for s in ranking.index if sectors[s] == sector and abs(ranking[s]) <= 0.05]
            if not peers:
                continue
            control = ranking.loc[peers].abs().idxmin()
            pairs.append((symbol, control))
            groups.add(sector)
            if len(pairs) == 5:
                break
        if len(pairs) >= 3:
            picks[i] = pairs
    return picks


def setup(market, vix):
    """Evaluate the initial signal using only closes known by this session."""
    if len(market) < 7 or market.iloc[-2] / market.iloc[-7] - 1 > -0.03 or market.iloc[-1] / market.iloc[-2] - 1 < 0.01:
        return False
    prior = vix.get(market.index[-2], np.nan)
    history = vix.reindex(market.index[-254:-2]).dropna()
    if not np.isfinite(prior) or len(history) < 240:
        raise RuntimeError("Missing India VIX history for rebound screening")
    return bool(prior >= history.quantile(0.75))


def liquid_peers(raw, close, turnover, sectors, market):
    """Freeze same-sector peers on the signal day. Only the top 500 by 20-day median value qualify."""
    day = market.index[-1]
    names = sorted(s for s in close if sectors.get(s) and s != "NIFTYBEES")
    median = turnover[names].rolling(20).median().loc[day]
    prices = raw[names].copy()
    prices.loc[day] = prices.loc[day].where(median.rank(method="first", ascending=False) <= 500)
    events = market.index == day
    picks = select_baskets(prices, close[names].assign(NIFTYBEES=market), turnover, sectors, day, events=events)
    return [peer for _, peer in picks.get(len(market) - 1, [])]
