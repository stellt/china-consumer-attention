"""Wikipedia pageviews via the public Wikimedia REST API.

Pageviews are the cleanest open attention source available: free, documented,
licensed CC0, available daily since 2015-07, and not resampled between pulls
(unlike Google Trends). We use agent=user to exclude self-identified bots.

API docs: https://doc.wikimedia.org/generated-data-platform/aqs/analytics-api/
"""
from __future__ import annotations

import logging
import time
from pathlib import Path
from urllib.parse import quote

import pandas as pd
import requests

log = logging.getLogger(__name__)

API = (
    "https://wikimedia.org/api/rest_v1/metrics/pageviews/per-article/"
    "{project}/all-access/user/{article}/daily/{start}/{end}"
)
# Wikimedia asks automated clients for a descriptive User-Agent.
USER_AGENT = "attnfactor/0.1 (academic research; https://github.com/)"


def fetch_article(
    article: str,
    lang: str,
    start: str,
    end: str,
    session: requests.Session | None = None,
) -> pd.Series:
    """Daily user pageviews for one article. Returns an empty Series on 404."""
    s = session or requests.Session()
    url = API.format(
        project=f"{lang}.wikipedia",
        article=quote(article, safe=""),
        start=pd.Timestamp(start).strftime("%Y%m%d"),
        end=pd.Timestamp(end).strftime("%Y%m%d"),
    )
    r = s.get(url, headers={"User-Agent": USER_AGENT}, timeout=30)
    if r.status_code == 404:
        log.warning("no pageviews for %s:%s (missing article or no data)", lang, article)
        return pd.Series(dtype="float64", name=f"{lang}:{article}")
    r.raise_for_status()
    items = r.json()["items"]
    idx = pd.to_datetime([it["timestamp"][:8] for it in items], format="%Y%m%d")
    return pd.Series([it["views"] for it in items], index=idx, name=f"{lang}:{article}", dtype="float64")


def fetch_universe(
    names: list[dict],
    start: str,
    end: str,
    cache_dir: Path | None = None,
    pause: float = 0.2,
) -> pd.DataFrame:
    """Daily pageviews summed across each name's articles, per language.

    Returns a long DataFrame with columns [date, ticker, source, views] where
    source is e.g. ``wiki_en`` / ``wiki_zh``. Each language is kept as its own
    source so the composite can weight English (global/US retail) and Chinese
    (mainland/HK retail) attention separately.
    """
    session = requests.Session()
    frames = []
    for n in names:
        for lang, articles in n.get("wiki", {}).items():
            series = []
            for art in articles:
                cache = cache_dir / f"wiki_{lang}_{art}.csv" if cache_dir else None
                if cache is not None and cache.exists():
                    s = pd.read_csv(cache, index_col=0, parse_dates=True).iloc[:, 0]
                else:
                    s = fetch_article(art, lang, start, end, session)
                    if cache is not None and not s.empty:
                        cache.parent.mkdir(parents=True, exist_ok=True)
                        s.to_csv(cache)
                    time.sleep(pause)
                if not s.empty:
                    series.append(s)
            if not series:
                continue
            # Sum across articles; a day counts only if at least one article has data.
            total = pd.concat(series, axis=1).sum(axis=1, min_count=1)
            frames.append(
                pd.DataFrame(
                    {"date": total.index, "ticker": n["ticker"], "source": f"wiki_{lang}", "views": total.values}
                )
            )
    if not frames:
        return pd.DataFrame(columns=["date", "ticker", "source", "views"])
    return pd.concat(frames, ignore_index=True)
