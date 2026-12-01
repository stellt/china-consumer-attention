"""Weekly long-short backtest on the attention signal, net of realistic costs."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class BacktestResult:
    returns: pd.DataFrame   # gross, cost, net per week
    weights: pd.DataFrame   # date x ticker
    stats: pd.Series


def _one_way_cost_bps(ticker: str, costs: dict) -> float:
    c = costs.get("commission_slippage_bps", 10)
    if ticker.endswith(".HK"):
        c += costs.get("hk_stamp_duty_bps", 10)
    return c


def long_short(
    panel: pd.DataFrame,
    signal: str = "attn",
    ret: str = "fwd_1w",
    quantile: float = 1 / 3,
    min_names: int = 6,
    costs: dict | None = None,
    allow_short: set[str] | None = None,
) -> BacktestResult:
    """Long the top ``quantile`` of names by signal, short the bottom, equal weight.

    Each leg has gross exposure 1 (dollar-neutral, 2x gross). Weights formed at
    the close of t earn ``ret`` over (t, t+1]; costs are charged on turnover at t
    and short borrow accrues weekly. ``allow_short`` restricts the short leg
    (e.g. mainland A-shares are hard to short); default: every name.
    """
    costs = costs or {}
    data = panel[[signal, ret]].dropna(subset=[signal])
    weights = {}
    for date, g in data.groupby(level="date"):
        g = g.droplevel("date")
        if len(g) < min_names:
            continue
        k = max(1, int(np.floor(len(g) * quantile)))
        ranked = g[signal].sort_values()
        shorts = [t for t in ranked.index[:k] if allow_short is None or t in allow_short]
        longs = list(ranked.index[-k:])
        w = pd.Series(0.0, index=g.index)
        w[longs] = 1 / len(longs)
        if shorts:
            w[shorts] = -1 / len(shorts)
        weights[date] = w
    W = pd.DataFrame(weights).T.fillna(0.0).sort_index()
    R = data[ret].unstack("ticker").reindex(index=W.index, columns=W.columns)

    gross = (W * R.fillna(0.0)).sum(axis=1)
    turnover = W.diff().abs()
    turnover.iloc[0] = W.iloc[0].abs()
    cost_bps = pd.Series({t: _one_way_cost_bps(t, costs) for t in W.columns})
    trading_cost = (turnover * cost_bps).sum(axis=1) / 1e4
    borrow = W.clip(upper=0).abs().sum(axis=1) * costs.get("short_borrow_bps_per_year", 300) / 1e4 / 52
    net = gross - trading_cost - borrow
    out = pd.DataFrame({"gross": gross, "cost": trading_cost + borrow, "net": net,
                        "turnover": turnover.sum(axis=1) / 2})
    return BacktestResult(out, W, performance(out["net"], out["turnover"]))


def performance(r: pd.Series, turnover: pd.Series | None = None, periods: int = 52) -> pd.Series:
    r = r.dropna()
    if r.empty:
        return pd.Series(dtype=float)
    equity = (1 + r).cumprod()
    dd = equity / equity.cummax() - 1
    ann_ret = r.mean() * periods
    ann_vol = r.std() * np.sqrt(periods)
    s = {
        "weeks": len(r),
        "ann_return": ann_ret,
        "ann_vol": ann_vol,
        "sharpe": ann_ret / ann_vol if ann_vol > 0 else np.nan,
        "t_stat": r.mean() / (r.std() / np.sqrt(len(r))) if r.std() > 0 else np.nan,
        "max_drawdown": dd.min(),
        "hit_rate": (r > 0).mean(),
    }
    if turnover is not None:
        s["avg_weekly_turnover"] = turnover.mean()
    return pd.Series(s)


# ---------------------------------------------------------------------------
# Desk-style portfolio
# ---------------------------------------------------------------------------

def sector_neutral_z(s: pd.Series, sectors: pd.Series) -> pd.Series:
    """Demean a cross-section within sector, then z-score it.

    Names alone in their sector that week get 0: with no peer to compare
    against, any signal is a sector bet.
    """
    sec = sectors.reindex(s.index)
    grp = s.groupby(sec)
    dm = s - grp.transform("mean")
    dm[grp.transform("size") < 2] = 0.0
    sd = dm.std()
    return dm / sd if sd and sd > 0 else dm * 0.0


def rolling_betas(weekly_ret: pd.DataFrame, market: pd.Series, window: int = 52, min_periods: int = 26) -> pd.DataFrame:
    """Trailing OLS beta of each name on the market, using returns up to and including t."""
    m = market.reindex(weekly_ret.index)
    cov = weekly_ret.rolling(window, min_periods=min_periods).cov(m)
    var = m.rolling(window, min_periods=min_periods).var()
    return cov.div(var, axis=0)


def desk_long_short(
    panel: pd.DataFrame,
    signal: str,
    sectors: dict[str, str],
    market: pd.Series | None = None,
    shortable: set[str] | None = None,
    costs: dict | None = None,
    band: float = 0.25,
    vol_floor: float = 0.02,
    min_names: int = 6,
    participation: float = 0.10,
    hedge_cost_bps: float = 1.0,
    rebalance_every: int = 1,
) -> BacktestResult:
    """Sector-neutral, vol-scaled, beta-hedged long-short with a no-trade band.

    ``rebalance_every`` = k only re-targets the book every k weeks (positions are
    held, and still earn returns and pay borrow, in between).

    Each Friday t, using only data up to t:
      1. target  w*_i ∝ sector-neutral z(signal)_i / max(vol_12w_i, vol_floor),
         re-demeaned within sector so each sector is dollar-neutral;
         names that cannot be borrowed are floored at 0 (this, and only this,
         can leave small sector and net exposures);
         scaled to gross exposure 2 (about 1 long, 1 short);
      2. no-trade band: a name is traded only if |w*_i − w_i| exceeds
         ``band`` × the average absolute target weight; otherwise it keeps
         its current weight (cuts turnover from noisy rank flips);
      3. hedge: the book's residual market beta (trailing 52-week betas) is
         offset with a short index position earning −β·r_mkt, costing
         ``hedge_cost_bps`` per unit traded (index futures, no stamp duty).

    Capacity: the AUM at which the week's largest trade, relative to that
    name's weekly dollar volume, equals ``participation``. The median across
    weeks is reported.
    """
    costs = costs or {}
    sec = pd.Series(sectors)
    fwd = panel["fwd_1w"].unstack("ticker")
    vol = panel["vol_12w"].unstack("ticker")
    sig = panel[signal].unstack("ticker")
    dvol = panel["dvol_usd_wk"].unstack("ticker") if "dvol_usd_wk" in panel else None
    ret = panel["ret_1w"].unstack("ticker")
    mkt = market if market is not None else ret.mean(axis=1)
    betas = rolling_betas(ret, mkt).reindex_like(ret)
    mkt_fwd = mkt.shift(-1).fillna(0.0)  # market return over (t, t+1]
    cost_bps = pd.Series({t: _one_way_cost_bps(t, costs) for t in sig.columns})

    cur = pd.Series(0.0, index=sig.columns)
    cur_hedge = 0.0
    rows, weights, caps = {}, {}, []
    k_week = -1
    for date in sig.index:
        s = sig.loc[date].dropna()
        if len(s) < min_names:
            continue
        k_week += 1
        if k_week % rebalance_every != 0 and cur.abs().sum() > 0:
            # hold: earn returns on current book, pay borrow, no trades
            b = betas.loc[date].reindex(cur.index).fillna(1.0)
            hedge = -float((cur * b).sum())
            r_names = fwd.loc[date].reindex(cur.index)
            gross_ret = float((cur * r_names.fillna(0.0)).sum()) + hedge * float(mkt_fwd.get(date, 0.0))
            tc = abs(hedge - cur_hedge) * hedge_cost_bps / 1e4
            borrow = float(cur.clip(upper=0).abs().sum()) * costs.get("short_borrow_bps_per_year", 300) / 1e4 / 52
            rows[date] = {"gross": gross_ret, "cost": tc + borrow, "net": gross_ret - tc - borrow,
                          "turnover": 0.0, "net_exposure": float(cur.sum()), "hedge": hedge}
            weights[date] = cur.copy()
            cur_hedge = hedge
            continue
        z = sector_neutral_z(s, sec)
        tgt = z / vol.loc[date].reindex(z.index).clip(lower=vol_floor).fillna(np.inf)
        # vol scaling breaks dollar neutrality within sectors; restore it
        tgt = tgt - tgt.groupby(sec.reindex(tgt.index)).transform("mean").fillna(0.0)
        if shortable is not None:
            tgt[~tgt.index.isin(list(shortable))] = tgt.clip(lower=0)
        gross = tgt.abs().sum()
        if gross == 0:
            continue
        tgt = 2 * tgt / gross
        tgt = tgt.reindex(sig.columns).fillna(0.0)

        thresh = band * tgt[tgt != 0].abs().mean()
        new = cur.copy()
        trade_mask = (tgt - cur).abs() > thresh
        new[trade_mask] = tgt[trade_mask]
        new[(tgt == 0) & (cur != 0)] = 0.0  # always exit names that left the universe
        trades = (new - cur).abs()

        b = betas.loc[date].reindex(new.index).fillna(1.0)
        hedge = -float((new * b).sum())
        r_names = fwd.loc[date].reindex(new.index)
        gross_ret = float((new * r_names.fillna(0.0)).sum()) + hedge * float(mkt_fwd.get(date, 0.0))
        tc = float((trades * cost_bps).sum()) / 1e4 + abs(hedge - cur_hedge) * hedge_cost_bps / 1e4
        borrow = float(new.clip(upper=0).abs().sum()) * costs.get("short_borrow_bps_per_year", 300) / 1e4 / 52
        rows[date] = {"gross": gross_ret, "cost": tc + borrow, "net": gross_ret - tc - borrow,
                      "turnover": float(trades.sum()) / 2, "net_exposure": float(new.sum()),
                      "hedge": hedge}
        weights[date] = new
        if dvol is not None:
            dv = dvol.loc[date].reindex(new.index)
            ratio = (trades / dv).replace([np.inf], np.nan).dropna()
            ratio = ratio[ratio > 0]
            if not ratio.empty:
                caps.append(participation / ratio.max())
        cur, cur_hedge = new, hedge

    out = pd.DataFrame(rows).T
    stats = performance(out["net"], out["turnover"])
    if caps:
        stats["capacity_usd_median"] = float(np.median(caps))
    return BacktestResult(out, pd.DataFrame(weights).T, stats)


def long_only_tilt(
    panel: pd.DataFrame,
    signal: str,
    sectors: dict[str, str],
    costs: dict | None = None,
    quantile: float = 1 / 3,
    vol_floor: float = 0.02,
    min_names: int = 6,
) -> BacktestResult:
    """Top ``quantile`` by sector-neutral signal, inverse-vol weighted, vs an equal-weight benchmark.

    Reports the *active* return (portfolio minus benchmark, net of the
    portfolio's trading costs), so the Sharpe in ``stats`` is an information ratio.
    """
    costs = costs or {}
    sec = pd.Series(sectors)
    fwd = panel["fwd_1w"].unstack("ticker")
    vol = panel["vol_12w"].unstack("ticker")
    sig = panel[signal].unstack("ticker")
    cost_bps = pd.Series({t: _one_way_cost_bps(t, costs) for t in sig.columns})
    cur = pd.Series(0.0, index=sig.columns)
    rows, weights = {}, {}
    for date in sig.index:
        s = sig.loc[date].dropna()
        if len(s) < min_names:
            continue
        z = sector_neutral_z(s, sec)
        k = max(1, int(np.floor(len(z) * quantile)))
        top = z.sort_values().index[-k:]
        iv = 1 / vol.loc[date].reindex(top).clip(lower=vol_floor).fillna(np.inf)
        w = (iv / iv.sum()).reindex(sig.columns).fillna(0.0)
        r = fwd.loc[date]
        port = float((w * r.fillna(0.0)).sum())
        bench = float(r.reindex(s.index).mean())
        trades = (w - cur).abs()
        tc = float((trades * cost_bps).sum()) / 1e4
        rows[date] = {"gross": port - bench, "cost": tc, "net": port - bench - tc, "turnover": float(trades.sum()) / 2}
        weights[date] = w
        cur = w
    out = pd.DataFrame(rows).T
    return BacktestResult(out, pd.DataFrame(weights).T, performance(out["net"], out["turnover"]))
