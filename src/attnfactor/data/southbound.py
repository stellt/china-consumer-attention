"""Southbound Stock Connect holdings: how much of each HK stock mainland investors own.

Mainland investors can only buy HK shares through Stock Connect, and HKEX
publishes their aggregate holding in every eligible stock each trading day
(CCASS "Stock Connect Shareholding"). The weekly change in that holding is a
direct measure of mainland money flowing into a name.

Sources, in order of preference:

1. **Tushare** ``hk_hold`` (free account; some endpoints need account points).
   Put the token in ``TUSHARE_TOKEN`` or in a one-line file ``.tushare_token``
   at the repo root (git-ignored). Rows with ``exchange == "HK"`` are
   southbound holdings of HK stocks. New free accounts have few points, and
   some endpoints refuse them; the error is logged and the run continues.
2. **CSV** in ``data/manual/southbound/`` with columns
   ``date, ticker, shares, pct_of_issued`` (e.g. saved from HKEX's
   Stock Connect Shareholding search, which covers recent history only).

Holdings are only reported for Connect-eligible stocks. A name that is not
eligible has *no* row, which is different from a zero holding, so missing
values are left missing.
"""
from __future__ import annotations

import logging
import os
from pathlib import Path

import pandas as pd

log = logging.getLogger(__name__)

COLUMNS = ["date", "ticker", "shares", "pct_of_issued"]


def hk_code_to_ticker(code: str) -> str:
    """'00700' / '00700.HK' / '700' -> '0700.HK' (Yahoo format, 4 digits)."""
    digits = str(code).split(".")[0].lstrip("0") or "0"
    return f"{int(digits):04d}.HK"


def from_tushare_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Normalise a Tushare hk_hold frame to COLUMNS (southbound rows only)."""
    df = df[df["exchange"] == "HK"]
    return pd.DataFrame({
        "date": pd.to_datetime(df["trade_date"], format="%Y%m%d"),
        "ticker": df["code"].map(hk_code_to_ticker),
        "shares": pd.to_numeric(df["vol"], errors="coerce"),
        "pct_of_issued": pd.to_numeric(df["ratio"], errors="coerce"),
    })


def fetch_tushare(tickers: list[str], start: str, end: str, cache: Path | None = None) -> pd.DataFrame:
    if cache is not None and cache.exists():
        return pd.read_csv(cache, parse_dates=["date"])
    token = os.environ.get("TUSHARE_TOKEN")
    token_file = Path(__file__).resolve().parents[3] / ".tushare_token"
    if not token and token_file.exists():
        token = token_file.read_text().strip()
    if not token:
        log.warning("no Tushare token (TUSHARE_TOKEN or .tushare_token); skipping southbound holdings")
        return pd.DataFrame(columns=COLUMNS)
    import tushare as ts  # optional dependency

    pro = ts.pro_api(token)
    frames = []
    for t in tickers:
        if not t.endswith(".HK"):
            continue
        code = f"{int(t.split('.')[0]):05d}"
        try:
            raw = pro.hk_hold(code=code, exchange="HK",
                              start_date=pd.Timestamp(start).strftime("%Y%m%d"),
                              end_date=pd.Timestamp(end).strftime("%Y%m%d"))
        except Exception as e:  # tushare raises plain Exceptions for permission / quota errors
            log.warning("Tushare hk_hold failed for %s: %s", t, e)
            if "权限" in str(e) or "积分" in str(e) or "permission" in str(e).lower():
                log.warning("Tushare account lacks access to hk_hold; stopping southbound fetch")
                break
            continue
        if raw is not None and not raw.empty:
            frames.append(from_tushare_frame(raw))
    out = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=COLUMNS)
    if cache is not None and not out.empty:
        cache.parent.mkdir(parents=True, exist_ok=True)
        out.to_csv(cache, index=False)
    return out


def load_csv(directory: Path) -> pd.DataFrame:
    paths = sorted(Path(directory).glob("*.csv"))
    if not paths:
        return pd.DataFrame(columns=COLUMNS)
    df = pd.concat([pd.read_csv(p, parse_dates=["date"]) for p in paths], ignore_index=True)
    missing = set(COLUMNS) - set(df.columns)
    if missing:
        raise ValueError(f"southbound CSVs missing columns: {sorted(missing)}")
    df["ticker"] = df["ticker"].map(hk_code_to_ticker)
    return df[COLUMNS]


def weekly_holdings(holdings: pd.DataFrame) -> pd.DataFrame:
    """Long holdings -> wide weekly % of issued shares, Friday-labelled.

    Uses the last report in each Sat-Fri week. HKEX publishes day-T holdings
    the next morning, and they reflect settled positions (trades from about two
    days earlier), so a value dated Friday is not known at the Friday close. ``features`` therefore lags this series by one week before it
    can enter a signal.
    """
    if holdings.empty:
        return pd.DataFrame()
    wide = holdings.pivot_table(index="date", columns="ticker", values="pct_of_issued", aggfunc="last")
    wide.index = pd.DatetimeIndex(wide.index)
    wk = wide.resample("W-FRI").last()
    return wk[wk.index <= wide.index.max()]
