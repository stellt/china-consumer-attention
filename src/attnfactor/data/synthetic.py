"""Simulated panel with a known attention effect.

Used by the test suite and by ``run_pipeline.py --synthetic`` to check that
the estimators recover a planted coefficient and that nothing looks ahead.
The data-generating process mirrors the real pipeline's timing:

* latent attention a_{i,d} follows an AR(1) with occasional viral jumps;
* daily pageviews are lognormal around exp(base_i + a_{i,d});
* the weekly return realised over week w+1 loads on the abnormal attention
  observed through week w with coefficient ``beta`` (plus market and noise).
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def simulate(
    n_names: int = 12,
    start: str = "2019-01-01",
    end: str = "2025-12-31",
    beta: float = 0.004,
    seed: int = 0,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (attention_long, prices_long) in the same schema as the real fetchers."""
    rng = np.random.default_rng(seed)
    days = pd.date_range(start, end, freq="D")
    tickers = [f"SYN{i:02d}" for i in range(n_names)]

    # Latent attention: AR(1) + rare jumps that decay.
    T = len(days)
    a = np.zeros((T, n_names))
    for t in range(1, T):
        jump = (rng.random(n_names) < 0.004) * rng.exponential(1.5, n_names)
        a[t] = 0.97 * a[t - 1] + 0.08 * rng.standard_normal(n_names) + jump
    base = rng.uniform(5, 9, n_names)
    views = np.exp(base + a + 0.15 * rng.standard_normal((T, n_names)))

    att = pd.DataFrame(views, index=days, columns=tickers)
    attention = (
        att.rename_axis("date").reset_index().melt(id_vars="date", var_name="ticker", value_name="views")
    )
    attention["source"] = "wiki_en"

    # Weekly abnormal attention on the same W-THU grid the pipeline uses.
    wk = att.resample("W-THU").sum()
    asvi = np.log(wk) - np.log(wk.shift(1).rolling(8).median())
    asvi.index = asvi.index + pd.Timedelta(days=1)  # label by the following Friday

    # Daily business-day prices whose Friday-to-Friday returns embed the effect.
    bdays = pd.bdate_range(start, end)
    fridays = bdays[bdays.weekday == 4]
    signal = asvi.reindex(fridays).fillna(0.0).to_numpy()
    mkt = 0.03 * rng.standard_normal(len(fridays))
    wret = np.zeros((len(fridays), n_names))
    # return over (Fri_{k-1}, Fri_k] depends on signal labelled Fri_{k-1}
    wret[1:] = beta * signal[:-1] + mkt[1:, None] + 0.05 * rng.standard_normal((len(fridays) - 1, n_names))

    # Spread each weekly return evenly over that week's business days.
    daily_ret = pd.DataFrame(0.0, index=bdays, columns=tickers)
    week_id = np.searchsorted(fridays.to_numpy(), bdays.to_numpy())
    for k in range(1, len(fridays)):
        in_week = week_id == k
        nd = in_week.sum()
        if nd:
            daily_ret.loc[in_week] = ((1 + wret[k]) ** (1 / nd) - 1)[None, :]
    close = 100 * (1 + daily_ret).cumprod()
    volume = pd.DataFrame(rng.lognormal(14, 0.5, close.shape), index=bdays, columns=tickers)
    prices = pd.DataFrame(
        {
            "date": np.repeat(bdays, n_names),
            "ticker": np.tile(tickers, len(bdays)),
            "close": close.to_numpy().ravel(),
            "volume": volume.to_numpy().ravel(),
        }
    )
    return attention, prices


def simulate_southbound(attention: pd.DataFrame, prices: pd.DataFrame, loading: float = 0.3,
                        seed: int = 0) -> pd.DataFrame:
    """Daily Southbound holdings (% of issued) that partly chase attention.

    Ownership drifts as a random walk, with daily changes that load on the
    previous day's abnormal pageviews. This gives the flow signal a realistic
    positive correlation with attention, so the orthogonalisation has
    something to remove.
    """
    rng = np.random.default_rng(seed)
    views = attention.pivot_table(index="date", columns="ticker", values="views")
    abn = np.log(views) - np.log(views.rolling(28, min_periods=7).median())
    bdays = pd.DatetimeIndex(sorted(prices["date"].unique()))
    abn = abn.reindex(bdays).shift(1).fillna(0.0)
    level0 = rng.uniform(2, 20, abn.shape[1])
    dpct = 0.05 * rng.standard_normal(abn.shape) + loading * 0.1 * abn.to_numpy()
    pct = np.clip(level0 + np.cumsum(dpct, axis=0), 0, 70)
    wide = pd.DataFrame(pct, index=bdays, columns=abn.columns)
    long = wide.rename_axis("date").reset_index().melt(id_vars="date", var_name="ticker", value_name="pct_of_issued")
    long["shares"] = np.nan
    return long[["date", "ticker", "shares", "pct_of_issued"]]


def simulate_earnings(prices: pd.DataFrame) -> pd.DataFrame:
    """Two announcements a year per name (late March, late August)."""
    tickers = sorted(prices["ticker"].unique())
    years = range(pd.Timestamp(prices["date"].min()).year, pd.Timestamp(prices["date"].max()).year + 1)
    rows = [{"ticker": t, "date": pd.Timestamp(f"{y}-{m}-{20 + i % 8}")}
            for i, t in enumerate(tickers) for y in years for m in (3, 8)]
    df = pd.DataFrame(rows)
    return df[df["date"] <= prices["date"].max()].assign(source="synthetic")
