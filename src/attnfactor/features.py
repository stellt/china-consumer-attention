"""Weekly panel construction: abnormal attention signals and controls.

Timing convention (the most important design choice in the project)
--------------------------------------------------------------------
Pageviews are UTC calendar days. HK closes at 16:00 HKT = 08:00 UTC, so a
Friday UTC day is *not* fully observed at the Friday HK close. We therefore:

* aggregate attention over weeks ending **Thursday** (UTC), which is complete
  by 08:00 HKT Friday, before the HK open;
* label that attention week by the **following Friday**, date t;
* trade at the close of Friday t and hold to the close of Friday t+1.

So ``signal[t]`` only uses data available before ``fwd_ret[t]`` begins. The
test ``test_no_lookahead`` perturbs future data and checks that past signals
do not move.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

ONE_DAY = pd.Timedelta(days=1)


def weekly_attention(attention: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Long [date, ticker, source, views] -> {source: wide weekly views (Fri-labelled)}."""
    out = {}
    for src, g in attention.groupby("source"):
        wide = g.pivot_table(index="date", columns="ticker", values="views", aggfunc="sum")
        wide.index = pd.DatetimeIndex(wide.index)
        # Daily sources need >= 4 observed days per week; weekly sources (e.g.
        # hand-collected RedNote counts dated on Thursdays) need their one row.
        spacing = pd.Series(wide.index).diff().median()
        weekly_source = pd.notna(spacing) and spacing >= pd.Timedelta(days=6)
        wk = wide.resample("W-THU").sum(min_count=1 if weekly_source else 4)
        wk = wk[wk.index <= wide.index.max()]  # drop a trailing partial week
        wk.index = wk.index + ONE_DAY
        out[src] = wk
    return out


def abnormal_attention(weekly_views: pd.DataFrame, lookback: int = 8) -> pd.DataFrame:
    """ASVI (Da, Engelberg & Gao 2011): log views minus log median of prior ``lookback`` weeks.

    Log differences make the signal scale-free, so a niche brand and a mega-brand
    are comparable, and the median baseline is robust to past spikes.
    """
    v = weekly_views.where(weekly_views > 0)
    baseline = v.shift(1).rolling(lookback, min_periods=lookback).median()
    return np.log(v) - np.log(baseline)


def rolling_z(df: pd.DataFrame, window: int = 52, min_periods: int = 26) -> pd.DataFrame:
    """Time-series z-score using only past data (stats exclude the current week)."""
    past = df.shift(1).rolling(window, min_periods=min_periods)
    return (df - past.mean()) / past.std()


def composite_signal(attention: pd.DataFrame, lookback: int = 8) -> tuple[pd.DataFrame, dict[str, pd.DataFrame]]:
    """Equal-weight average of per-source z-scored ASVI. Returns (composite, per_source)."""
    per_source = {src: rolling_z(abnormal_attention(wk, lookback)) for src, wk in weekly_attention(attention).items()}
    stacked = pd.concat(per_source, names=["source"])
    composite = stacked.groupby(level=1).mean()  # mean over available sources
    composite.index = pd.DatetimeIndex(composite.index)
    return composite.sort_index(), per_source


def weekly_prices(prices: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Friday closes and weekly dollar volume (wide, Fri-labelled)."""
    close = prices.pivot_table(index="date", columns="ticker", values="close")
    close.index = pd.DatetimeIndex(close.index)
    dvol = (prices.assign(dv=prices["close"] * prices["volume"])
            .pivot_table(index="date", columns="ticker", values="dv"))
    dvol.index = pd.DatetimeIndex(dvol.index)
    # last available close in each Sat..Fri week (handles Friday holidays)
    wk_close = close.resample("W-FRI").last()
    wk_dvol = dvol.resample("W-FRI").sum(min_count=1)
    complete = wk_close.index <= close.index.max()  # drop a trailing partial week
    return wk_close[complete], wk_dvol[complete]


def currency(ticker: str) -> str:
    return "HKD" if ticker.endswith(".HK") else "USD"


def eligible(prices: pd.DataFrame, rules: dict, fx_to_usd: dict) -> pd.DataFrame:
    """Point-in-time weekly eligibility mask (Fri-labelled, date x ticker).

    A name is eligible at Friday t if, using only data up to t:
      * it has traded for at least ``ipo_seasoning_weeks`` (first-print date),
        which drops the noisy post-IPO period when attention is mechanically high;
      * its median daily dollar volume over the trailing window is at least
        ``min_median_dollar_volume_usd`` (so the backtest could actually trade it);
      * its last close is at least ``min_price_local`` (penny-stock filter).
    """
    close = prices.pivot_table(index="date", columns="ticker", values="close")
    close.index = pd.DatetimeIndex(close.index)
    vol = prices.pivot_table(index="date", columns="ticker", values="volume").reindex_like(close)
    fx = pd.Series({t: fx_to_usd.get(currency(t), 1.0) for t in close.columns})
    dv_usd = close * vol * fx
    window_days = rules.get("dollar_volume_window_weeks", 13) * 5
    med_dv = dv_usd.rolling(window_days, min_periods=window_days // 2).median()

    first = close.apply(lambda c: c.first_valid_index())
    wk_close = close.resample("W-FRI").last()
    seasoned = pd.DataFrame(
        {t: wk_close.index >= first[t] + pd.Timedelta(weeks=rules.get("ipo_seasoning_weeks", 13)) for t in close.columns},
        index=wk_close.index,
    )
    liquid = med_dv.resample("W-FRI").last() >= rules.get("min_median_dollar_volume_usd", 0)
    priced = wk_close >= rules.get("min_price_local", 0)
    return seasoned & liquid.reindex_like(seasoned).fillna(False) & priced.fillna(False)


def build_panel(
    attention: pd.DataFrame,
    prices: pd.DataFrame,
    horizons=(1, 2, 4, 8),
    rules: dict | None = None,
    fx_to_usd: dict | None = None,
    southbound: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Stacked (date, ticker) panel with signal, controls and forward returns.

    If ``rules`` is given, rows failing point-in-time eligibility are dropped.
    Forward returns are kept even if a name later becomes ineligible, so there
    is no survivorship in the outcome variable.
    """
    signal, per_source = composite_signal(attention)
    close, dvol = weekly_prices(prices)
    ret = close.pct_change(fill_method=None)

    cols = {
        "attn": signal,
        "ret_1w": ret,                                   # short-term reversal control
        "ret_4w": close.pct_change(4, fill_method=None),  # momentum control
        "vol_12w": ret.rolling(12, min_periods=8).std(),
        "log_dvol": np.log(dvol.rolling(4, min_periods=2).mean().where(lambda x: x > 0)),
        # weekly dollar volume in USD (trailing 4-week mean), for capacity estimates
        "dvol_usd_wk": dvol.rolling(4, min_periods=2).mean()
        * pd.Series({t: (fx_to_usd or {}).get(currency(t), 1.0) for t in dvol.columns}),
    }
    for src, s in per_source.items():
        cols[f"attn_{src}"] = s
    if southbound is not None and not southbound.empty:
        # Holdings dated Friday t are published after the t close: lag one week.
        sb = southbound.reindex(close.index).shift(1)
        cols["sb_pct"] = sb                  # mainland ownership, % of issued shares
        cols["sb_dpct_1w"] = sb.diff()       # weekly change = southbound flow
        # Investor-flow signal: weekly ownership change, z-scored against the
        # name's own past (a 0.5pp move means more for a 2%-owned stock).
        cols["flow"] = rolling_z(sb.diff())
    for h in horizons:
        # cumulative return from close of t to close of t+h
        cols[f"fwd_{h}w"] = close.shift(-h) / close - 1

    idx = close.index
    panel = pd.concat({k: v.reindex(idx) for k, v in cols.items()}, axis=1)
    panel = panel.stack(level=1, future_stack=True)
    panel.index.names = ["date", "ticker"]
    if rules is not None:
        mask = eligible(prices, rules, fx_to_usd or {}).reindex(idx).stack(future_stack=True)
        mask.index.names = ["date", "ticker"]
        panel = panel[mask.reindex(panel.index).fillna(False).astype(bool)]
    panel = panel.dropna(subset=["attn", "ret_1w"]).sort_index()
    # Slow version: trailing 4-week mean of the weekly signal (past data only).
    # Fixed ex ante at 4 weeks to match the shortest horizon where attention
    # effects are typically reported; trades far less than the weekly signal.
    panel["attn_4w"] = panel.groupby(level="ticker")["attn"].transform(lambda x: x.rolling(4, min_periods=2).mean())
    if "flow" in panel:
        panel["attn_perp"] = orthogonalize(panel, "attn", "flow")
    return panel


def orthogonalize(panel: pd.DataFrame, y: str, x: str, min_names: int = 6) -> pd.Series:
    """Residual of ``y`` on ``x`` from a separate cross-sectional OLS each week.

    ``attn_perp`` is consumer attention with the part explained by same-week
    Southbound flow removed: the "buzz the money hasn't reacted to yet".
    Uses only the week-t cross-section, so it adds no look-ahead.
    """
    out = pd.Series(np.nan, index=panel.index)
    for _, g in panel[[y, x]].dropna().groupby(level="date"):
        if len(g) < min_names or g[x].std() == 0:
            continue
        b = np.polyfit(g[x], g[y], 1)
        out.loc[g.index] = g[y] - np.polyval(b, g[x])
    return out


def add_earnings_flag(panel: pd.DataFrame, dates: pd.DataFrame, windows: pd.DataFrame | None = None) -> pd.DataFrame:
    """Add ``earn_next``: True if the holding week starting at Friday t may contain results.

    Flags an exact announcement dated in [t, t+7] (inclusive at both ends, because
    an after-close release on Friday t moves the price inside the holding week) or
    any overlap with an uncovered statutory window. Conservative by design: it
    over-excludes rather than leaving earnings news in the "clean" sample.
    """
    panel = panel.copy()
    flag = pd.Series(False, index=panel.index)
    t = panel.index.get_level_values("date")
    tk = panel.index.get_level_values("ticker")
    week_end = t + pd.Timedelta(days=7)
    for ticker, d in dates.groupby("ticker")["date"]:
        m = tk == ticker
        if not m.any():
            continue
        dd = np.sort(d.to_numpy(dtype="datetime64[ns]"))
        lo = np.searchsorted(dd, t[m].to_numpy(dtype="datetime64[ns]"), side="left")
        hi = np.searchsorted(dd, week_end[m].to_numpy(dtype="datetime64[ns]"), side="right")
        flag[m] = hi > lo
    if windows is not None and not windows.empty:
        for _, w in windows.iterrows():
            m = (tk == w["ticker"]) & (t <= w["win_end"]) & (week_end >= w["win_start"])
            flag[m] = True
    panel["earn_next"] = flag.to_numpy()
    return panel