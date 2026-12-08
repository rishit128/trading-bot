"""Score the broker's research calls on the price (src.data.house_call_score): per kind of call, how many hit the target, the stop
their time limit or the broker's own BOOK PROFIT exit, and the average return after costs. Only calls read while still open,
within a day of being published, count.

Prices: the Angel One 5-minute bars the intraday engine saves (intraday.db, table angel_bars; since 2026-10-22). A call is
scored only when its stock has bars from before it was published, so the entry is the first bar after publication and never
a later one (the earlier Yahoo download covered one month only, so an older call was entered at the first bar Yahoo still
had). Costs: src.data.house_call_score.cost_of (intraday for Intraday calls, delivery for the rest).

    python scripts/score_house_calls.py"""

import sys
from datetime import timedelta
from pathlib import Path

import pandas as pd
from sqlalchemy import select

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.app.wiring import house_calls_db_url, intraday_db_url  # noqa: E402
from src.data.house_call_score import Call, booked_price, score_call  # noqa: E402
from src.data.india import IST  # noqa: E402
from src.database import HouseCallEvent, make_session_factory  # noqa: E402


def calls_first_seen_open():
    """(the calls read while still open within a day of being published, the number of distinct calls read)."""
    with make_session_factory(house_calls_db_url())() as s:
        events = list(s.scalars(select(HouseCallEvent).order_by(HouseCallEvent.first_seen)))
    first, last = {}, {}
    for e in events:
        first.setdefault((e.symbol, e.kind, e.side, e.published), e)
        last[(e.symbol, e.kind, e.side, e.published)] = e  # the latest state: how the broker ended it, if it did
    calls = [
        Call(
            e.symbol,
            e.kind,
            e.side,
            pd.Timestamp(e.published, tz="UTC").to_pydatetime(),
            e.entry_low,
            e.entry_high,
            e.stop,
            e.target,
            pd.Timestamp(e.valid_to).date() if e.valid_to else None,
            pd.Timestamp(end.exit_at, tz="UTC").to_pydatetime() if (end := last[key]).exit_at else None,
            booked_price(end.exit_comment),
        )
        for key, e in first.items()
        if e.is_open and e.first_seen - e.published <= timedelta(days=1)
    ]
    return calls, len(first)


def angel_bars(symbols):
    """symbol -> the saved Angel One 5-minute bars (IST index, Open High Low Close)."""
    from sqlalchemy import create_engine

    if not symbols:
        return {}
    marks = ",".join("?" * len(symbols))
    with create_engine(intraday_db_url()).connect() as con:
        raw = pd.read_sql(
            f"select symbol, ts, open, high, low, close from angel_bars where symbol in ({marks}) order by symbol, ts",
            con.connection,
            params=list(symbols),
        )
    raw["ts"] = pd.to_datetime(raw["ts"], utc=True).dt.tz_convert(IST)
    out = {}
    for symbol, g in raw.groupby("symbol"):
        frame = g.drop_duplicates("ts").set_index("ts")[["open", "high", "low", "close"]]
        out[symbol] = frame.rename(columns=str.title)
    return out


def main():
    calls, total = calls_first_seen_open()
    print(
        f"{total} distinct calls read, {len(calls)} read while still open within a day of being published (the rest are skipped: once a call is closed only the winners stay listed, and a call first read days late has part of its outcome already known)"
    )
    bars = angel_bars(sorted({c.symbol for c in calls}))
    rows, early = [], 0
    for c in calls:
        b = bars.get(c.symbol)
        if b is not None and b.index[0] > pd.Timestamp(c.published).tz_convert(IST) - pd.Timedelta(hours=18):
            early += 1  # published before this stock's bars start: its true entry cannot be known
            continue
        outcome = score_call(c, b) if b is not None else None
        rows.append(
            {
                "symbol": c.symbol,
                "kind": c.kind,
                "side": c.side,
                "published": c.published,
                **(outcome.__dict__ if outcome else {"result": "NO_DATA"}),
            }
        )
    print(f"left out: {early} calls published before their stock's saved Angel One bars start")
    df = pd.DataFrame(rows)
    print(df.to_string(index=False, formatters={"gross": "{:+.2%}".format, "net": "{:+.2%}".format}, na_rep="-"))
    done = df[df["result"].isin(["TARGET", "STOP", "BOOKED", "TIME"])]
    print("\nresolved calls by kind and side (net of 0.21% for Intraday, 1.27% delivery for the rest):")
    for (kind, side), g in done.groupby(["kind", "side"]):
        print(
            f"  {kind:<12} {side:<5} n={len(g):<3} target {(g.result == 'TARGET').mean():.0%}  booked {(g.result == 'BOOKED').mean():.0%}"
            f"  stop {(g.result == 'STOP').mean():.0%}"
            f"  mean net {g.net.mean():+.2%}  | stop and target ignored: direction right {(g.drift > 0).mean():.0%}, mean {g.drift.mean():+.2%}"
        )
    print(
        f"\nall resolved calls: n={len(done)}, mean net {done.net.mean():+.2%}, won {(done.net > 0).mean():.0%}"
        f" ({(done.result == 'TARGET').sum()} target, {(done.result == 'BOOKED').sum()} booked, {(done.result == 'STOP').sum()} stopped,"
        f" {(done.result == 'TIME').sum()} out of time)"
    )
    print("\nA verdict needs at least 100 resolved calls of a kind; fewer than that is only a first look.")


if __name__ == "__main__":
    main()
