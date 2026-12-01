"""Cross-sectional and time-series tests of the attention signal."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.stats.multitest import multipletests
from statsmodels.tsa.stattools import grangercausalitytests

CONTROLS = ["ret_1w", "ret_4w", "vol_12w", "log_dvol"]


@dataclass
class FMResult:
    coef: pd.Series
    tstat: pd.Series
    n_periods: int
    avg_n: float
    avg_r2: float
    lambdas: pd.DataFrame

    def table(self) -> pd.DataFrame:
        return pd.DataFrame({"coef": self.coef, "t (NW)": self.tstat})


def _nw_tstat(x: pd.Series, lags: int) -> float:
    """t-stat of the mean of x with Newey-West (Bartlett) standard errors."""
    x = x.dropna().to_numpy()
    n = len(x)
    if n < 3:
        return np.nan
    e = x - x.mean()
    var = e @ e / n
    for L in range(1, min(lags, n - 1) + 1):
        w = 1 - L / (lags + 1)
        var += 2 * w * (e[L:] @ e[:-L]) / n
    return x.mean() / np.sqrt(var / n)


def fama_macbeth(
    panel: pd.DataFrame,
    y: str = "fwd_1w",
    x: list[str] | None = None,
    min_names: int = 6,
    nw_lags: int | None = None,
    standardize: bool = True,
) -> FMResult:
    """Fama-MacBeth: weekly cross-sectional OLS, then time-series mean of slopes.

    Regressors are cross-sectionally standardised each week, so a coefficient
    is the return spread per 1 s.d. of the characteristic. For h-week overlapping
    forward returns use nw_lags >= h (default: max(4, h)).
    """
    x = x or ["attn", *CONTROLS]
    h = int(y.split("_")[1].rstrip("w")) if y.startswith("fwd_") else 1
    nw_lags = nw_lags if nw_lags is not None else max(4, h)
    rows, r2s, ns = {}, [], []
    for date, g in panel[[y, *x]].dropna().groupby(level="date"):
        if len(g) < min_names or g[y].std() == 0:
            continue
        X = g[x]
        if standardize:
            sd = X.std()
            if (sd == 0).any():
                continue
            X = (X - X.mean()) / sd
        res = sm.OLS(g[y], sm.add_constant(X)).fit()
        rows[date] = res.params
        r2s.append(res.rsquared)
        ns.append(len(g))
    lam = pd.DataFrame(rows).T
    coef = lam.mean()
    t = lam.apply(lambda c: _nw_tstat(c, nw_lags))
    return FMResult(coef, t, len(lam), float(np.mean(ns)) if ns else np.nan,
                    float(np.mean(r2s)) if r2s else np.nan, lam)


def pooled_two_way(panel: pd.DataFrame, y: str = "fwd_1w", x: list[str] | None = None):
    """Pooled OLS with week fixed effects (demeaned) and SEs clustered by ticker and week.

    A robustness check on Fama-MacBeth; with few names, clustered SEs are
    fragile, which is why FM is the headline estimator.
    """
    x = x or ["attn", *CONTROLS]
    d = panel[[y, *x]].dropna()
    # week fixed effects via within-week demeaning
    d = d - d.groupby(level="date").transform("mean")
    groups = np.column_stack([
        pd.factorize(d.index.get_level_values("ticker"))[0],
        pd.factorize(d.index.get_level_values("date"))[0],
    ])
    return sm.OLS(d[y], d[x]).fit(cov_type="cluster", cov_kwds={"groups": groups})


def granger_by_name(panel: pd.DataFrame, max_lag: int = 4, signal: str = "attn", alpha: float = 0.10) -> pd.DataFrame:
    """Per-name Granger test that attention helps predict next-week returns.

    Lag order chosen by BIC on a VAR-style OLS; p-values are then corrected
    across names with Benjamini-Hochberg, because 12 tests at 5% would produce
    a "significant" name by chance more often than not.
    """
    out = []
    for tkr, g in panel.groupby(level="ticker"):
        d = g.droplevel("ticker")[["ret_1w", signal]].dropna()
        if len(d) < 60:
            continue
        bics = {}
        for p in range(1, max_lag + 1):
            lagged = pd.concat({f"{c}_l{k}": d[c].shift(k) for c in d for k in range(1, p + 1)}, axis=1)
            dd = pd.concat([d["ret_1w"], lagged], axis=1).dropna()
            bics[p] = sm.OLS(dd["ret_1w"], sm.add_constant(dd.iloc[:, 1:])).fit().bic
        p = min(bics, key=bics.get)
        res = grangercausalitytests(d[["ret_1w", signal]], maxlag=[p])
        f, pval = res[p][0]["ssr_ftest"][:2]
        out.append({"ticker": tkr, "lag": p, "F": f, "p": pval, "n": len(d)})
    df = pd.DataFrame(out)
    if not df.empty:
        rej, q, *_ = multipletests(df["p"], alpha=alpha, method="fdr_bh")
        df["q_bh"] = q
        df["reject_at_q"] = rej
    return df.set_index("ticker") if not df.empty else df


def event_study(
    events: pd.DataFrame,
    prices: pd.DataFrame,
    panel: pd.DataFrame,
    signal: str = "attn",
    window: tuple[int, int] = (-1, 1),
    max_staleness_days: int = 10,
) -> tuple[pd.DataFrame, dict]:
    """Does attention measured *before* a results announcement predict the reaction?

    For each exact announcement (ticker, date):
      * day 0 = first trading day on or after the date (HK firms often release
        after the close or at lunch, hence the [-1, +1] window);
      * CAR = sum of daily returns minus the equal-weight universe return over
        the window;
      * pre-announcement signal = the last weekly value dated strictly before
        the window opens (and at most ``max_staleness_days`` old).

    Returns the event-level frame and a dict of results: OLS of CAR and |CAR|
    on the standardised signal with SEs clustered by announcement month, and
    mean CAR by signal tercile. A positive CAR slope says attention anticipated
    good news (information); a positive |CAR| slope alone says attention flags
    big surprises in either direction.
    """
    close = prices.pivot_table(index="date", columns="ticker", values="close")
    close.index = pd.DatetimeIndex(close.index)
    ret = close.pct_change(fill_method=None)
    abn = ret.sub(ret.mean(axis=1), axis=0)
    days = abn.index
    sig = panel[signal].dropna()

    rows = []
    for _, e in events.iterrows():
        t = e["ticker"]
        if t not in abn.columns:
            continue
        i0 = days.searchsorted(pd.Timestamp(e["date"]))
        a, b = i0 + window[0], i0 + window[1]
        if a < 1 or b >= len(days):
            continue
        car = abn[t].iloc[a:b + 1]
        if car.isna().any():
            continue
        try:
            s_t = sig.xs(t, level="ticker")
        except KeyError:
            continue
        s_t = s_t[s_t.index < days[a]]
        if s_t.empty or (days[a] - s_t.index[-1]).days > max_staleness_days:
            continue
        rows.append({"ticker": t, "date": days[i0], "car": car.sum(), "pre_signal": s_t.iloc[-1]})
    ev = pd.DataFrame(rows)
    if len(ev) < 20:
        return ev, {"n_events": len(ev)}

    ev["z"] = (ev["pre_signal"] - ev["pre_signal"].mean()) / ev["pre_signal"].std()
    groups = pd.factorize(ev["date"].dt.to_period("M"))[0]
    X = sm.add_constant(ev[["z"]])
    fit = sm.OLS(ev["car"], X).fit(cov_type="cluster", cov_kwds={"groups": groups})
    fit_abs = sm.OLS(ev["car"].abs(), X).fit(cov_type="cluster", cov_kwds={"groups": groups})
    ev["tercile"] = pd.qcut(ev["pre_signal"], 3, labels=["low", "mid", "high"])
    terc = ev.groupby("tercile", observed=True)["car"].agg(["mean", "count"])
    return ev, {
        "n_events": len(ev),
        "car_slope": fit.params["z"], "car_t": fit.tvalues["z"],
        "abs_car_slope": fit_abs.params["z"], "abs_car_t": fit_abs.tvalues["z"],
        "terciles": terc,
    }