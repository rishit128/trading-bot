"""The frozen Market Rebound screen shared by research and paper trading."""

import numpy as np


def market_events(market):
    return market.pct_change(5, fill_method=None).shift().le(-0.05) & market.pct_change(fill_method=None).ge(0.01)


def select_baskets(raw, close, turnover, sectors, start):
    symbols = [s for s in close if sectors.get(s)]
    days = close.index
    market = close.NIFTYBEES
    history = close[symbols].pct_change(5, fill_method=None).shift()
    bounce = close[symbols].pct_change(fill_method=None)
    liquid = turnover[symbols].rolling(20).median() >= 100_000_000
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
