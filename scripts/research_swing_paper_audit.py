"""Read-only signal and opportunity-cost audit for the swing paper account."""

import sqlite3
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.engine.costs import SLIPPAGE, india_delivery_fees  # noqa: E402

TICKET = 4_400
QUERY = """
WITH last AS (
    SELECT max(id) AS id FROM decisions
    WHERE strategy_version = 'swing-v8' AND bar_date IS NOT NULL
    GROUP BY symbol, bar_date
), first_block AS (
    SELECT symbol, bar_date, min(created_at) AS first_seen FROM decisions
    WHERE strategy_version = 'swing-v8' AND final_action = 'BUY' AND risk_reason LIKE 'no room:%'
    GROUP BY symbol, bar_date
)
SELECT d.symbol, d.bar_date, d.final_action, d.rule_action, d.final_confidence,
       d.risk_approved, d.risk_reason, d.candidate_source,
       o.entry_date, o.exit_date, o.entry_price, o.exit_price, o.gross_return, o.hit_stop, b.first_seen,
       p.opened_at AS held_since
FROM last
JOIN decisions d ON d.id = last.id
LEFT JOIN decision_outcomes o ON o.symbol = d.symbol AND o.bar_date = d.bar_date AND o.horizon = 5
LEFT JOIN paper_positions p ON p.symbol = d.symbol
LEFT JOIN first_block b ON b.symbol = d.symbol AND b.bar_date = d.bar_date
"""


def trade_net(row):
    buy, sell = row.entry_price * (1 + SLIPPAGE), row.exit_price * (1 - SLIPPAGE)
    shares = int(TICKET / (buy + india_delivery_fees("BUY", buy)))
    if not shares:
        return float("nan")
    paid, received = shares * buy, shares * sell
    fees = india_delivery_fees("BUY", paid) + india_delivery_fees("SELL", received)
    return (received - paid - fees) / paid


def observed_open(conn, symbol, day, after):
    row = conn.execute(
        "select open from intraday_bars where symbol=? and day=? and ts>? and open>0 order by ts limit 1", (symbol, day, after)
    ).fetchone()
    return row[0] if row else float("nan")


def main():
    uri = (ROOT / "trading.db").as_uri() + "?mode=ro"
    with sqlite3.connect(uri, uri=True) as conn:
        trades = pd.read_sql_query("select * from paper_trades", conn)
        decisions = pd.read_sql_query(QUERY, conn)
        account = conn.execute("select cash, initial_cash, last_mark from paper_account").fetchone()
        marks = (
            pd.read_sql_query(
                "select created_at, equity from equity_history order by created_at", conn, parse_dates=["created_at"]
            )
            .set_index("created_at")
            .equity
        )
        deposits = (
            pd.read_sql_query("select added_at, amount from capital_additions", conn, parse_dates=["added_at"])
            .set_index("added_at")
            .amount
        )
    flows = pd.Series(0.0, index=marks.index)
    for at, amount in deposits.items():
        position = marks.index.searchsorted(at)
        if 0 < position < len(marks):
            flows.iloc[position] += amount
    nav = ((marks - flows) / marks.shift()).fillna(1).cumprod()
    print(f"Marked TWR {nav.iloc[-1] - 1:+.2%}, drawdown {(nav / nav.cummax() - 1).min():.2%}")
    with sqlite3.connect(uri, uri=True) as conn:
        legacy = pd.read_sql_query(
            """
            SELECT d.bar_date, d.final_confidence, o.gross_return
            FROM decisions d JOIN decision_outcomes o
            ON o.symbol=d.symbol AND o.bar_date=d.bar_date AND o.horizon=20
            WHERE d.id IN (SELECT MAX(id) FROM decisions
                           WHERE strategy_version <> 'swing-v8' AND candidate_source <> 'held'
                           AND final_action='BUY' GROUP BY bar_date,symbol)
            """,
            conn,
        )
    wins, losses = trades.net_pnl[trades.net_pnl > 0], trades.net_pnl[trades.net_pnl < 0]
    holding = (pd.to_datetime(trades.closed_at) - pd.to_datetime(trades.opened_at)).dt.total_seconds() / 86400
    print(f"Account cash/contributed/equity {account}")
    print(
        f"Trades {len(trades)}, win {len(wins) / len(trades):.1%}, avg win/loss {wins.mean():.2f}/{losses.mean():.2f}, "
        f"PF {wins.sum() / -losses.sum():.3f}, net {trades.net_pnl.sum():.2f}, "
        f"expectancy {trades.net_pnl.mean():.2f}, fees {trades.fees.sum():.2f}, hold {holding.mean():.1f} calendar days"
    )
    print(trades.groupby("reason").net_pnl.agg(["size", "mean", "sum"]).round(2).to_string())
    dates = decisions.bar_date
    blocked = decisions[(decisions.final_action == "BUY") & decisions.risk_reason.str.startswith("no room:", na=False)]
    labels = blocked.dropna(subset=["entry_price", "exit_price"]).copy()
    held = (
        decisions[
            (decisions.candidate_source == "held")
            & (decisions.held_since.str[:10] < dates)
            & (decisions.held_since.str[:10] < "2026-12-09")
        ]
        .dropna(subset=["exit_price"])
        .copy()
    )
    uri = (ROOT / "intraday.db").as_uri() + "?mode=ro"
    with sqlite3.connect(uri, uri=True) as conn:
        labels["entry_price"] = [observed_open(conn, row.symbol, row.entry_date, row.first_seen) for row in labels.itertuples()]
        first_by_day = labels.groupby("bar_date").first_seen.min()
        held = held[held.bar_date.isin(first_by_day.index)]
        held["after_price"] = [
            observed_open(conn, row.symbol, row.entry_date, first_by_day[row.bar_date]) for row in held.itertuples()
        ]
    available = labels.dropna(subset=["entry_price"]).copy()
    available["net"] = available.apply(trade_net, axis=1)
    valid = available.dropna(subset=["net"])
    print(
        f"Exposure rejections {len(blocked)}, with labels {len(labels)}, post-decision prices {len(available)}, "
        f"affordable {len(valid)}, dates {valid.bar_date.nunique()}, stocks {valid.symbol.nunique()}, "
        f"net {valid.net.mean():+.2%}, positive {valid.net.gt(0).sum()}"
    )
    held["marked"] = held.exit_price / held.after_price - 1
    matched = (
        valid.groupby("bar_date")
        .net.mean()
        .to_frame("blocked")
        .join(held.dropna(subset=["marked"]).groupby("bar_date").marked.mean().rename("held"), how="inner")
    )
    print(
        f"Same-day average across {len(matched)} dates, blocked {matched.blocked.mean():+.2%}, "
        f"pre-v8 holdings {matched.held.mean():+.2%}, spread {(matched.blocked - matched.held).mean():+.2%}"
    )
    print(matched.round(4).to_string())
    print(
        f"Legacy 20-session confidence Spearman {legacy.final_confidence.rank().corr(legacy.gross_return.rank()):+.3f}, "
        f"n={len(legacy)}, dates={legacy.bar_date.nunique()}"
    )
    print("V8 confidence values", decisions.loc[decisions.final_action == "BUY", "final_confidence"].value_counts().to_dict())


if __name__ == "__main__":
    main()
