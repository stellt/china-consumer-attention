"""Daily news-article counts per company from the GDELT DOC 2.0 API.

GDELT monitors online news worldwide and machine-translates non-English
coverage, so an English query also matches Chinese-language articles. The
``timelinevolraw`` mode returns the daily number of matching articles
(``value``) and the total number of articles monitored that day (``norm``).
We keep both: ``value / norm`` removes swings in GDELT's own coverage.

Coverage starts 2017-01-01. Requests spanning more than a week return daily
steps, so each name is normally one request (about 4 minutes for 45 names at
GDELT's one-request-per-5-seconds limit).

Docs: https://blog.gdeltproject.org/gdelt-doc-2-0-api-debuts/
"""
from __future__ import annotations

import logging
import time
from pathlib import Path

import pandas as pd
import requests

from attnfactor.data._http import get as http_get

log = logging.getLogger(__name__)

API = "https://api.gdeltproject.org/api/v2/doc/doc"
GDELT_START = pd.Timestamp("2017-01-01")


def parse_timeline(payload: dict) -> pd.DataFrame:
    """JSON from mode=timelinevolraw -> DataFrame [date, value, norm]."""
    timeline = payload.get("timeline") or []
    if not timeline:
        return pd.DataFrame(columns=["date", "value", "norm"])
    data = timeline[0].get("data", [])
    df = pd.DataFrame(data)
    if df.empty:
        return pd.DataFrame(columns=["date", "value", "norm"])
    df["date"] = pd.to_datetime(df["date"].str[:8], format="%Y%m%d")
    if "norm" not in df:
        df["norm"] = pd.NA
    return df[["date", "value", "norm"]].astype({"value": "float64"})


def _request(s: requests.Session, query: str, a: pd.Timestamp, b: pd.Timestamp) -> pd.DataFrame:
    params = {
        "query": query,
        "mode": "timelinevolraw",
        "format": "json",
        "startdatetime": a.strftime("%Y%m%d000000"),
        "enddatetime": b.strftime("%Y%m%d235959"),
    }
    r = http_get(s, API, params=params, timeout=90, max_retries=2, base_wait=60.0)
    if r.status_code == 429:
        raise RuntimeError("GDELT is still rate-limiting this IP after backoff; re-run later "
                           "(completed names are cached) or pass --skip news")
    r.raise_for_status()
    try:
        return parse_timeline(r.json())
    except ValueError:  # GDELT returns plain-text errors for bad queries
        log.warning("GDELT error for %r: %s", query, r.text[:200])
        return pd.DataFrame(columns=["date", "value", "norm"])


def _is_daily(df: pd.DataFrame) -> bool:
    return len(df) > 1 and df["date"].diff().dropna().median() <= pd.Timedelta(days=1)


def fetch_query(query: str, start: str, end: str, session: requests.Session | None = None,
                pause: float = 5.0) -> pd.DataFrame:
    """Daily [date, value, norm] for one query.

    Spans longer than a week come back at daily resolution, so we first ask for
    the whole range in one request (one call per name). If the response is not
    daily, we fall back to one request per calendar year. ``pause`` keeps us at
    GDELT's documented limit of one request every 5 seconds.
    """
    s = session or requests.Session()
    start_ts = max(pd.Timestamp(start), GDELT_START)
    end_ts = pd.Timestamp(end)
    whole = _request(s, query, start_ts, end_ts)
    time.sleep(pause)
    if whole.empty or _is_daily(whole):
        return whole
    log.info("GDELT returned non-daily steps for %r; fetching year by year", query)
    frames = []
    for y in range(start_ts.year, end_ts.year + 1):
        a = max(start_ts, pd.Timestamp(f"{y}-01-01"))
        b = min(end_ts, pd.Timestamp(f"{y}-12-31"))
        frames.append(_request(s, query, a, b))
        time.sleep(pause)
    frames = [f for f in frames if not f.empty]
    if not frames:
        return pd.DataFrame(columns=["date", "value", "norm"])
    return pd.concat(frames, ignore_index=True).drop_duplicates("date")


def fetch_universe(queries: dict[str, str], start: str, end: str, cache_dir: Path | None = None) -> pd.DataFrame:
    """{ticker: query} -> long [date, ticker, source, views] with source='news'.

    ``views`` is articles per million monitored articles, so GDELT's growing
    coverage over time does not show up as rising attention.
    """
    session = requests.Session()
    out = []
    for ticker, q in queries.items():
        cache = cache_dir / f"gdelt_{ticker}.csv" if cache_dir else None
        if cache is not None and cache.exists():
            df = pd.read_csv(cache, parse_dates=["date"])
        else:
            df = fetch_query(q, start, end, session)
            if cache is not None and not df.empty:
                cache.parent.mkdir(parents=True, exist_ok=True)
                df.to_csv(cache, index=False)
        if df.empty:
            log.warning("no GDELT coverage for %s (%r)", ticker, q)
            continue
        norm = pd.to_numeric(df["norm"], errors="coerce")
        views = df["value"] / norm * 1e6 if norm.notna().all() else df["value"]
        out.append(pd.DataFrame({"date": df["date"], "ticker": ticker, "source": "news", "views": views}))
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame(columns=["date", "ticker", "source", "views"])
