"""Shared HTTP settings for the public-data fetchers.

Wikimedia's User-Agent policy (https://meta.wikimedia.org/wiki/User-Agent_policy)
asks automated clients to identify themselves with a way to reach the operator;
generic or contact-less agents get throttled first. We point at the public repo,
which carries an issue tracker, so no personal name or email is needed.

``get`` retries HTTP 429/503 politely: it honours ``Retry-After`` when the
server sends it and otherwise backs off exponentially. It never retries faster
than the server asks.
"""
from __future__ import annotations

import logging
import time

import requests

log = logging.getLogger(__name__)

REPO_URL = "https://github.com/stellt/china-consumer-attention"
USER_AGENT = f"china-consumer-attention/0.2 (+{REPO_URL}; research use)"
RETRY_STATUS = {429, 503}


def get(
    session: requests.Session,
    url: str,
    params: dict | None = None,
    timeout: int = 60,
    max_retries: int = 4,
    base_wait: float = 10.0,
) -> requests.Response:
    headers = {"User-Agent": USER_AGENT}
    for attempt in range(max_retries + 1):
        r = session.get(url, params=params, headers=headers, timeout=timeout)
        if r.status_code not in RETRY_STATUS or attempt == max_retries:
            return r
        retry_after = r.headers.get("Retry-After")
        wait = float(retry_after) if retry_after and retry_after.isdigit() else base_wait * 2 ** attempt
        log.warning("HTTP %s from %s; waiting %.0fs (attempt %d/%d)", r.status_code, url.split("?")[0],
                    wait, attempt + 1, max_retries)
        time.sleep(wait)
    return r
