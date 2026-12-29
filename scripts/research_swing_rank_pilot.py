"""Small chronological ranking pilot on forward paper snapshots, read-only.

Fixed five features and ridge penalty, no fit/parameter selection on test dates.
The first non-held BUY snapshot per stock/bar is the feature source. Actual
entry proxy is the first archived 5-minute open after the decision on the
label entry date; exit is the recorded five-session close. Train only using
outcomes closed before the test entry date. Compare each day's top pick
against the momentum-only pick from the identical affordable candidates.
"""

import json
import sqlite3

import numpy as np
import pandas as pd
from research_swing_paper_audit import ROOT, observed_open, trade_net

SQL = """
SELECT d.symbol,d.created_at,d.snapshot_json,o.entry_date,o.exit_date,o.exit_price
FROM decisions d
JOIN decision_outcomes o ON o.symbol=d.symbol AND o.bar_date=d.bar_date AND o.horizon=5
WHERE d.id IN (
    SELECT MIN(id) FROM decisions
    WHERE candidate_source <> 'held' AND final_action='BUY' AND snapshot_json IS NOT NULL
    GROUP BY symbol,bar_date
)
"""

FEATURES = ["momentum", "rsi", "stretch", "atr", "volume_ratio"]


def features(snapshot):
    row = json.loads(snapshot)
    price = float(row["price"])
    return dict(
        momentum=float(row["momentum_12_1"]),
        rsi=float(row["rsi"]),
        stretch=price / float(row["ma50"]) - 1,
        atr=float(row["atr"]) / price,
        volume_ratio=float(row["volume"]) / float(row["avg_volume"]),
    )


def main():
    with sqlite3.connect((ROOT / "trading.db").as_uri() + "?mode=ro", uri=True) as conn:
        data = pd.read_sql_query(SQL, conn)
    rows = []
    with sqlite3.connect((ROOT / "intraday.db").as_uri() + "?mode=ro", uri=True) as conn:
        for row in data.itertuples():
            try:
                values = features(row.snapshot_json)
            except (ValueError, KeyError, TypeError, ZeroDivisionError):
                continue
            entry = observed_open(conn, row.symbol, row.entry_date, row.created_at)
            if not np.isfinite(entry):
                continue
            net = trade_net(pd.Series({"entry_price": entry, "exit_price": row.exit_price}))
            if np.isfinite(net) and np.isfinite(list(values.values())).all():
                rows.append(
                    {"symbol": row.symbol, "entry_date": row.entry_date, "exit_date": row.exit_date, "net": net, **values}
                )
    sample = pd.DataFrame(rows).drop_duplicates(["symbol", "entry_date"])
    print(f"Raw decisions {len(data)}, priced affordable rows {len(sample)}, dates {sample.entry_date.nunique()}")
    pairs = []
    for day, candidates in sample.groupby("entry_date"):
        past = sample[sample.exit_date < day]
        if past.entry_date.nunique() < 15 or len(candidates) < 3:
            continue
        train = past[FEATURES]
        mean, scale = train.mean(), train.std().clip(lower=1e-8)
        x = np.clip(((train - mean) / scale).to_numpy(), -5, 5)
        y = (past.net - past.net.mean()).to_numpy()
        weights = np.linalg.solve(x.T @ x + np.eye(len(FEATURES)) * len(train), x.T @ y)
        latest = np.clip(((candidates[FEATURES] - mean) / scale).to_numpy(), -5, 5)
        model = candidates.iloc[np.argmax(latest @ weights)]
        control = candidates.loc[candidates.momentum.idxmax()]
        pairs.append({"date": day, "model": model.net, "momentum": control.net, "same_pick": model.symbol == control.symbol})
    result = pd.DataFrame(pairs)
    if result.empty:
        print("No date met the fixed training and candidate requirements.")
        return
    print(result.to_string(index=False))
    edge = result.model - result.momentum
    print(
        f"Test dates {len(result)}, model {result.model.mean():+.2%}, momentum {result.momentum.mean():+.2%}, "
        f"edge {edge.mean():+.2%}, date wins {edge.gt(0).sum()}, same picks {result.same_pick.sum()}"
    )


if __name__ == "__main__":
    main()
