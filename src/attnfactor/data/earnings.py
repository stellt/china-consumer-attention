"""Results-announcement dates, used to separate attention from earnings news.

Free, complete earnings calendars for HK stocks don't exist, so dates are
combined from three sources in order of trust:

1. ``data/manual/earnings/*.csv`` with columns ``ticker, date`` (hand-checked
   against HKEXnews results announcements). Always wins.
2. Yahoo Finance via ``yfinance`` (``Ticker.get_earnings_dates``). Coverage of
   HK names is patchy, so ``coverage_report`` shows what is missing.
3. A **statutory window** fallback for HK names: the Listing Rules require
   annual results within 3 months of the year end and interim results within
   2 months of the half-year end, and most firms report in the last month
   before the deadline. A name-period with no exact date gets that month
   flagged as a possible earnings window. Windows are only used to *exclude*
   weeks, never for the event study, which needs exact dates.
"""
from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd

log = logging.getLogger(__name__)


def load_manual(directory: Path) -> pd.DataFrame:
    paths = sorted(Path(directory).glob("*.csv"))
    if not paths:
        return pd.DataFrame(columns=["ticker", "date"])
    df = pd.concat([pd.read_csv(p, parse_dates=["date"]) for p in paths], ignore_index=True)
    return df[["ticker", "date"]].assign(source="manual")


def fetch_yfinance(tickers: list[str], cache: Path | None = None, limit: int = 60) -> pd.DataFrame:
    if cache is not None and cache.exists():
        return pd.read_csv(cache, parse_dates=["date"])
    import yfinance as yf

    rows = []
    for t in tickers:
        try:
            ed = yf.Ticker(t).get_earnings_dates(limit=limit)
        except Exception as e:  # yfinance raises a variety of errors for missing data
            log.warning("no Yahoo earnings dates for %s: %s", t, e)
            continue
        if ed is None or ed.empty:
            continue
        dates = pd.DatetimeIndex(ed.index).tz_localize(None).normalize()
        rows.append(pd.DataFrame({"ticker": t, "date": dates}))
    out = pd.concat(rows, ignore_index=True) if rows else pd.DataFrame(columns=["ticker", "date"])
    out = out[out["date"] <= pd.Timestamp.today()].assign(source="yahoo")
    if cache is not None and not out.empty:
        cache.parent.mkdir(parents=True, exist_ok=True)
        out.to_csv(cache, index=False)
    return out


def combine(manual: pd.DataFrame, yahoo: pd.DataFrame, tolerance_days: int = 10) -> pd.DataFrame:
    """Manual dates, plus Yahoo dates not within ``tolerance_days`` of a manual one."""
    if manual.empty:
        out = yahoo
    elif yahoo.empty:
        out = manual
    else:
        keep = []
        for _, r in yahoo.iterrows():
            m = manual.loc[manual["ticker"] == r["ticker"], "date"]
            if m.empty or (m - r["date"]).abs().min() > pd.Timedelta(days=tolerance_days):
                keep.append(r)
        out = pd.concat([manual, pd.DataFrame(keep)], ignore_index=True)
    return out.drop_duplicates(["ticker", "date"]).sort_values(["ticker", "date"]).reset_index(drop=True)


def statutory_windows(tickers: list[str], fy_end_month: dict[str, int], start: str, end: str) -> pd.DataFrame:
    """[ticker, period_end, win_start, win_end] reporting windows for HK names."""
    rows = []
    for t in tickers:
        if not t.endswith(".HK"):
            continue
        fy = fy_end_month.get(t, 12)
        for year in range(pd.Timestamp(start).year - 1, pd.Timestamp(end).year + 1):
            annual_end = pd.Timestamp(year=year, month=fy, day=1) + pd.offsets.MonthEnd(0)
            interim_end = annual_end - pd.DateOffset(months=6) + pd.offsets.MonthEnd(0)
            for period_end, months in ((annual_end, 3), (interim_end, 2)):
                deadline = period_end + pd.DateOffset(months=months) + pd.offsets.MonthEnd(0)
                rows.append({"ticker": t, "period_end": period_end,
                             "win_start": deadline - pd.Timedelta(days=30), "win_end": deadline})
    df = pd.DataFrame(rows)
    return df[(df["win_end"] >= pd.Timestamp(start)) & (df["win_start"] <= pd.Timestamp(end))].reset_index(drop=True)


def uncovered_windows(windows: pd.DataFrame, dates: pd.DataFrame, slack_days: int = 45) -> pd.DataFrame:
    """Windows with no exact announcement date within ``slack_days`` of them."""
    keep = []
    for _, w in windows.iterrows():
        d = dates.loc[dates["ticker"] == w["ticker"], "date"]
        near = d[(d >= w["win_start"] - pd.Timedelta(days=slack_days)) & (d <= w["win_end"] + pd.Timedelta(days=slack_days))]
        if near.empty:
            keep.append(w)
    return pd.DataFrame(keep, columns=windows.columns)


def coverage_report(windows: pd.DataFrame, dates: pd.DataFrame) -> pd.DataFrame:
    """Per ticker: reporting periods, periods with an exact date, share covered."""
    unc = uncovered_windows(windows, dates)
    total = windows.groupby("ticker").size().rename("periods")
    missing = unc.groupby("ticker").size().rename("missing") if not unc.empty else pd.Series(dtype=int, name="missing")
    rep = pd.concat([total, missing], axis=1).fillna(0).astype(int)
    rep["covered_pct"] = (1 - rep["missing"] / rep["periods"]) * 100
    return rep.sort_values("covered_pct")
