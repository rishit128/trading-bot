"""Read-only Yahoo and Angel One daily candles for the separate Rebound paper ledger."""

import logging
import time
from pathlib import Path

import pandas as pd
import yfinance as yf

from src.data.angel import CANDLE_PACE, CANDLE_TRIES, AngelSession, load_tokens
from src.data.market_data import fetch_daily_bars

log = logging.getLogger(__name__)
CACHE = Path(__file__).resolve().parents[2] / "research_cache"


class DailyFeed:
    def __init__(self, refresh):
        self.refresh = refresh
        self.session = AngelSession()
        self.tokens = load_tokens(CACHE) if refresh else {}
        self.folder = CACHE / "rebound_daily"
        self.folder.mkdir(exist_ok=True)

    def bars(self, symbol, end):
        if Path(symbol).name != symbol:
            raise ValueError("Invalid stock symbol")
        path = self.folder / f"{symbol}.csv"
        if path.exists():
            cached = pd.read_csv(path, index_col=0, parse_dates=True).loc[:end]
            if end in cached.index:
                return cached
        if not self.refresh:
            raise RuntimeError(f"Missing cached candles for {symbol} on {end.date()}")
        start = end - pd.Timedelta(days=420 if symbol == "NIFTYBEES" else 90)
        for attempt in range(CANDLE_TRIES):
            time.sleep(CANDLE_PACE * (attempt + 1))
            try:
                reply = self.session.api().getCandleData(
                    dict(
                        exchange="NSE",
                        symboltoken=self.tokens[symbol],
                        interval="ONE_DAY",
                        fromdate=f"{start:%Y-%m-%d} 09:15",
                        todate=f"{end:%Y-%m-%d} 15:30",
                    )
                )
                if not reply.get("status"):
                    raise RuntimeError("Candle request rejected")
                rows = reply["data"] or []
                if not rows or rows[-1][0][:10] != end.date().isoformat():
                    raise RuntimeError("Incomplete daily candles")
                break
            except Exception:
                if attempt + 1 == CANDLE_TRIES:
                    log.warning("Angel daily data unavailable for %s, checking Yahoo", symbol)
                    self.preload([symbol], end)
                    if path.exists():
                        cached = pd.read_csv(path, index_col=0, parse_dates=True).loc[:end]
                        if end in cached.index:
                            return cached
                    raise RuntimeError(f"Daily candle request failed for {symbol}") from None
        frame = pd.DataFrame(rows, columns=["day", "Open", "High", "Low", "Close", "Volume"])
        frame.index = pd.to_datetime(frame.pop("day")).dt.tz_localize(None).dt.normalize()
        frame = frame.astype(float).sort_index().loc[:end]
        frame = frame[(frame.Open > 0) & (frame.Close > 0) & (frame.Volume >= 0)]
        if frame.index.has_duplicates:
            raise ValueError(f"Duplicate candles for {symbol}")
        if not frame.empty:
            tmp = path.with_suffix(".tmp")
            frame.to_csv(tmp)
            tmp.replace(path)
        return frame

    def preload(self, symbols, end):
        """Use bulk daily bars first, leaving gaps for paced Angel requests."""
        for offset in range(0, len(symbols), 100):
            batch = symbols[offset : offset + 100]
            data = yf.download(
                [s + ".NS" for s in batch],
                group_by="ticker",
                period="2y" if batch == ["NIFTYBEES"] else "3mo",
                auto_adjust=False,
                progress=False,
                threads=5,
                timeout=12,
            )
            if data is None or data.empty:
                raise RuntimeError("Bulk daily feed unavailable")
            for symbol in batch:
                if symbol + ".NS" not in data.columns.get_level_values(0) or Path(symbol).name != symbol:
                    continue
                frame = data[symbol + ".NS"][["Open", "High", "Low", "Close", "Volume"]].dropna()
                frame.index = frame.index.tz_localize(None).normalize()
                frame = frame.loc[:end]
                if end not in frame.index or frame.index.has_duplicates or (frame[["Open", "Close"]] <= 0).any().any():
                    continue
                path = self.folder / f"{symbol}.csv"
                tmp = path.with_suffix(".tmp")
                frame.to_csv(tmp)
                tmp.replace(path)

    def panels(self, days, sectors):
        """Fetch the whole mapped universe only after the initial market rebound. Resume scans from disk."""
        symbols = sorted(s for s in sectors if sectors[s] and (s in self.tokens or not self.refresh) and s != "NIFTYBEES")
        if self.refresh:
            missing = []
            for symbol in symbols:
                path = self.folder / f"{symbol}.csv"
                if not path.exists() or str(days[-1].date()) not in path.read_text():
                    missing.append(symbol)
            self.preload(missing, days[-1])
        frames = {}
        failures = 0
        for symbol in symbols:
            try:
                frame = self.bars(symbol, days[-1])
            except RuntimeError:
                failures += 1
                if self.refresh and failures >= 10:
                    raise
                continue
            if days[-1] in frame.index:
                frames[symbol] = frame
        if len(frames) < max(1000, 0.90 * len(symbols)):
            raise RuntimeError(f"Insufficient daily coverage: {len(frames)}/{len(symbols)}")

        def panel(field):
            return pd.DataFrame({s: f[field] for s, f in frames.items()}).reindex(days)

        raw, close, volume = panel("Open"), panel("Close"), panel("Volume")
        if close.tail(20).notna().all().sum() < max(500, 0.80 * len(symbols)):
            raise RuntimeError("Insufficient complete histories to rank 500 stocks")
        return raw, close, close * volume


def volatility(refresh, through):
    path = CACHE / "index_INDIAVIX_3y.pkl"
    series = pd.read_pickle(path).sort_index() if path.exists() else pd.Series(dtype=float)
    if refresh and (series.empty or series.index[-1] < through):
        latest = fetch_daily_bars("^INDIAVIX", period="2y", timeout=15)
        if latest is not None:
            series = latest.Close.combine_first(series)
    return series.loc[:through]
