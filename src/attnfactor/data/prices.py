"""Daily adjusted prices and volume from Yahoo Finance (via yfinance)."""
from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd

log = logging.getLogger(__name__)


def fetch_prices(tickers: list[str], start: str, end: str, cache: Path | None = None) -> pd.DataFrame:
    """Long DataFrame [date, ticker, close, volume] with split/dividend-adjusted closes."""
    if cache is not None and cache.exists():
        return pd.read_csv(cache, parse_dates=["date"])
    import yfinance as yf  # imported lazily so tests don't need network deps

    raw = yf.download(tickers, start=start, end=end, auto_adjust=True, progress=False, group_by="ticker")
    frames = []
    for t in tickers:
        try:
            df = raw[t][["Close", "Volume"]].dropna(subset=["Close"])
        except KeyError:
            log.warning("no price data for %s", t)
            continue
        frames.append(
            pd.DataFrame({"date": df.index, "ticker": t, "close": df["Close"].values, "volume": df["Volume"].values})
        )
    out = pd.concat(frames, ignore_index=True)
    if cache is not None:
        cache.parent.mkdir(parents=True, exist_ok=True)
        out.to_csv(cache, index=False)
    return out
