"""End-to-end run: fetch -> panel -> tests -> backtest -> reports/results.md.

    python scripts/run_pipeline.py              # live data (needs network)
    python scripts/run_pipeline.py --synthetic  # simulated data with a planted effect
"""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from attnfactor import backtest, features, models, report  # noqa: E402
from attnfactor.data import prices as px  # noqa: E402
from attnfactor.data import earnings, gdelt, search_index, southbound, synthetic, wikipedia  # noqa: E402

HORIZONS = (1, 2, 4, 8)


def load_data(cfg: dict, synthetic_run: bool, end: str, skip: set[str]):
    """Returns (attention_long, prices_long, southbound_weekly)."""
    start = cfg["sample"]["start"]
    if synthetic_run:
        att, prices = synthetic.simulate(start=start, end=end)
        return att, prices, southbound.weekly_holdings(synthetic.simulate_southbound(att, prices))
    raw = ROOT / "data" / "raw"
    src = yaml.safe_load((ROOT / "config" / "attention_sources.yaml").read_text())
    tickers = [n["ticker"] for n in cfg["names"]]

    parts = []
    if "wiki" not in skip:
        wiki_names = [{"ticker": t, "wiki": w} for t, w in src["wiki"].items()]
        parts.append(wikipedia.fetch_universe(wiki_names, start, end, cache_dir=raw / "wiki"))
    if "news" not in skip:  # first run is slow (GDELT asks for ~5 s between requests); cached after
        parts.append(gdelt.fetch_universe(src["gdelt"], start, end, cache_dir=raw / "gdelt"))
    parts.append(search_index.load_manual(ROOT / "data" / "manual"))  # Google Trends etc.
    attention = pd.concat([p for p in parts if not p.empty], ignore_index=True)

    holdings = None
    if "southbound" not in skip:
        h = southbound.load_csv(ROOT / "data" / "manual" / "southbound")
        if h.empty:
            h = southbound.fetch_tushare(tickers, start, end, cache=raw / "southbound.csv")
        holdings = southbound.weekly_holdings(h)

    prices = px.fetch_prices(tickers, start, end, cache=raw / "prices.csv")
    return attention, prices, holdings


def fmt(df: pd.DataFrame, digits: int = 4) -> str:
    return df.round(digits).to_markdown()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--end", default=None, help="last date (default: today; fixed 2026-11-27 for --synthetic)")
    ap.add_argument("--skip", default="", help="comma list of sources to skip: wiki,news,southbound")
    args = ap.parse_args()
    if args.end is None:  # pin the synthetic run so its numbers are reproducible
        args.end = "2026-11-27" if args.synthetic else pd.Timestamp.today().strftime("%Y-%m-%d")
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    cfg = yaml.safe_load((ROOT / "config" / "universe.yaml").read_text())
    split = pd.Timestamp(cfg["sample"]["in_sample_end"])
    attention, prices, holdings = load_data(cfg, args.synthetic, args.end, set(filter(None, args.skip.split(","))))
    # earnings dates: exact (manual > Yahoo) plus statutory windows where no exact date exists
    tickers = [n["ticker"] for n in cfg["names"]]
    if args.synthetic:
        ev_dates = synthetic.simulate_earnings(prices)
        windows = pd.DataFrame(columns=["ticker", "period_end", "win_start", "win_end"])
    else:
        ev_dates = earnings.combine(earnings.load_manual(ROOT / "data" / "manual" / "earnings"),
                                    earnings.fetch_yfinance(tickers, cache=ROOT / "data" / "raw" / "earnings_yahoo.csv"))
        all_windows = earnings.statutory_windows(
            tickers, {n["ticker"]: n.get("fiscal_year_end_month", 12) for n in cfg["names"]},
            cfg["sample"]["start"], args.end)
        windows = earnings.uncovered_windows(all_windows, ev_dates)
        (ROOT / "reports").mkdir(exist_ok=True)
        earnings.coverage_report(all_windows, ev_dates).to_csv(ROOT / "reports" / "earnings_coverage.csv")

    market = None
    if not args.synthetic:
        hsi = px.fetch_prices(["^HSI"], cfg["sample"]["start"], args.end, cache=ROOT / "data" / "raw" / "hsi.csv")
        if not hsi.empty:
            c = hsi.set_index("date")["close"]
            c.index = pd.DatetimeIndex(c.index)
            wk = c.resample("W-FRI").last()
            market = wk[wk.index <= c.index.max()].pct_change(fill_method=None)

    min_n = cfg["eligibility"].get("min_names_per_week", 6)
    if args.synthetic:
        min_n = 6  # the simulated panel has 12 names
    panel = features.build_panel(attention, prices, HORIZONS, rules=cfg["eligibility"], fx_to_usd=cfg["fx_to_usd"],
                                 southbound=holdings)
    panel = features.add_earnings_flag(panel, ev_dates, windows)
    nc = {n["ticker"] for n in cfg["names"] if n.get("new_consumption")}
    if args.synthetic:
        nc = set(sorted(panel.index.get_level_values("ticker").unique())[:4])
    panel["nc"] = panel.index.get_level_values("ticker").isin(nc).astype(float)
    panel["attn_x_nc"] = panel["attn"] * panel["nc"]

    out = ROOT / "reports"
    tag = "synthetic" if args.synthetic else "live"
    (out / "figures").mkdir(parents=True, exist_ok=True)

    dates = panel.index.get_level_values("date")
    samples = {"in-sample": panel[dates <= split], "held-out": panel[dates > split], "full": panel}

    lines = [f"# Results ({tag} data)\n",
             f"Panel: {panel.index.get_level_values('ticker').nunique()} names, "
             f"{dates.nunique()} weeks, {dates.min():%Y-%m-%d} to {dates.max():%Y-%m-%d}. "
             f"In-sample ends {split:%Y-%m-%d}.\n"]

    # 1. Fama-MacBeth, next-week returns: consumer attention, investor flow, horse race
    has_flow = "flow" in panel
    specs = {"consumer attention": ["attn", *models.CONTROLS]}
    if has_flow:
        specs["investor flow"] = ["flow", *models.CONTROLS]
        specs["horse race"] = ["attn", "flow", *models.CONTROLS]
        specs["attention net of flow"] = ["attn_perp", "flow", *models.CONTROLS]
    lines.append("## 1. Fama-MacBeth, next-week return\n")
    lines.append("Coefficients are return per 1 cross-sectional s.d.; t-stats use Newey-West SEs. "
                 "Specs with `flow` use only Connect-eligible HK names.\n")
    summary = {}
    for name, p in samples.items():
        for spec, x in specs.items():
            fm = models.fama_macbeth(p, "fwd_1w", x=x, min_names=min_n)
            for v in ("attn", "flow", "attn_perp"):
                if v in x:
                    summary[(name, spec, v)] = {"coef": fm.coef[v], "t (NW)": fm.tstat[v],
                                                 "weeks": fm.n_periods, "avg names": fm.avg_n}
    summ = pd.DataFrame(summary).T
    summ.index.names = ["sample", "spec", "signal"]
    lines.append(fmt(summ) + "\n")
    fm_full = models.fama_macbeth(samples["full"], "fwd_1w", x=specs["horse race" if has_flow else "consumer attention"],
                                  min_names=min_n)
    lines.append("Full-sample " + ("horse race" if has_flow else "consumer attention") + " with controls:\n")
    lines.append(fmt(fm_full.table()) + "\n")

    # 2. Horizon profile (price pressure vs. reversal)
    rows = {}
    for h in HORIZONS:
        fm = models.fama_macbeth(samples["full"], f"fwd_{h}w", min_names=min_n)
        rows[h] = {"coef": fm.coef["attn"], "t": fm.tstat["attn"]}
    hz = pd.DataFrame(rows).T
    lines.append("## 2. Attention coefficient by horizon (full sample)\n")
    lines.append(fmt(hz) + "\n")
    report.plot_horizon(hz, out / "figures" / f"horizon_{tag}.png", " (synthetic)" if args.synthetic else "")
    lines.append(f"![horizon](figures/horizon_{tag}.png)\n")

    # 3. Pooled with week FE and two-way clustering
    pooled = models.pooled_two_way(samples["full"])
    lines.append("## 3. Pooled OLS, week fixed effects, SEs clustered by name and week\n")
    lines.append(fmt(pd.DataFrame({"coef": pooled.params, "t": pooled.tvalues})) + "\n")

    # 4. Per-name Granger with FDR control
    gr = models.granger_by_name(samples["in-sample"])
    lines.append("## 4. Granger causality, attention → returns, per name (in-sample, BH-adjusted)\n")
    lines.append((fmt(gr) if not gr.empty else "_not enough history_") + "\n")

    # 5. Earnings: exclusion test and pre-announcement event study
    clean = samples["full"][~samples["full"]["earn_next"]]
    share = 1 - len(clean) / len(samples["full"])
    lines.append("## 5. Is it just earnings news?\n")
    lines.append(f"**(a) Excluding holding weeks that may contain results** ({share:.1%} of name-weeks dropped; "
                 f"{len(ev_dates)} exact dates, {len(windows)} statutory windows without an exact date).\n")
    ex = {}
    for spec in ("consumer attention", "horse race"):
        if spec in specs:
            for lab, p in (("all weeks", samples["full"]), ("ex-earnings", clean)):
                fm = models.fama_macbeth(p, "fwd_1w", x=specs[spec], min_names=min_n)
                for v in ("attn", "flow"):
                    if v in specs[spec]:
                        ex[(spec, lab, v)] = {"coef": fm.coef[v], "t (NW)": fm.tstat[v]}
    lines.append(fmt(pd.DataFrame(ex).T) + "\n")
    ev, es = models.event_study(ev_dates, prices, panel)
    lines.append("**(b) Event study: attention in the week before results vs. the [-1,+1] day market-adjusted reaction (CAR).**\n")
    if "car_slope" in es:
        lines.append(f"{es['n_events']} events. CAR on pre-announcement attention (per 1 s.d.): "
                     f"{es['car_slope']*1e4:.1f} bp (t = {es['car_t']:.2f}). |CAR| on attention: "
                     f"{es['abs_car_slope']*1e4:.1f} bp (t = {es['abs_car_t']:.2f}). SEs clustered by month.\n")
        lines.append(fmt(es["terciles"]) + "\n")
    else:
        lines.append(f"_only {es['n_events']} usable events_\n")

    # 6. New-consumption subgroup
    # Only weeks with at least 3 names on each side of the split: with one or two
    # new-consumption names, the standardised dummy and interaction blow up.
    full = samples["full"]
    sub_x = ["attn", "attn_x_nc", "nc", *models.CONTROLS]
    counts = full[sub_x + ["fwd_1w"]].dropna().groupby(level="date")["nc"].agg(["sum", "size"])
    ok = counts.index[(counts["sum"] >= 3) & (counts["size"] - counts["sum"] >= 3)]
    sub_panel = full[full.index.get_level_values("date").isin(ok)]
    lines.append("## 6. New-consumption names vs the rest (full sample)\n")
    lines.append("`attn_x_nc` is the extra attention effect for the 2024-26 new-consumption names. "
                 "Uses only weeks with at least 3 names in each group.\n")
    if len(ok) >= 26:
        sub = models.fama_macbeth(sub_panel, "fwd_1w", x=sub_x, min_names=min_n)
        lines.append(f"{sub.n_periods} weeks.\n")
        lines.append(fmt(sub.table().loc[["attn", "attn_x_nc", "nc"]]) + "\n")
    else:
        lines.append(f"_only {len(ok)} weeks have at least 3 names in each group; not estimated_\n")

    # 7. Backtests: desk-style long-short per signal, naive baseline, long-only tilt
    sectors = {n["ticker"]: n["sector"] for n in cfg["names"]}
    shortable = {n["ticker"] for n in cfg["names"] if n.get("shortable", True)}
    if args.synthetic:
        tick = sorted(panel.index.get_level_values("ticker").unique())
        sectors = {t: f"sector{i % 3}" for i, t in enumerate(tick)}
        shortable = set(tick[:9])
    signals = ["attn"] + (["flow", "attn_perp"] if has_flow else [])
    runs = {}
    for sgl in signals:
        runs[(sgl, "desk long-short")] = backtest.desk_long_short(
            panel, sgl, sectors, market=market, shortable=shortable, costs=cfg["costs"], min_names=min_n)
    runs[("attn_4w", "desk L/S, 4-week rebalance")] = backtest.desk_long_short(
        panel, "attn_4w", sectors, market=market, shortable=shortable, costs=cfg["costs"], min_names=min_n,
        rebalance_every=4)
    runs[("attn", "naive tercile L/S")] = backtest.long_short(panel, costs=cfg["costs"], allow_short=shortable, min_names=min_n)
    runs[("attn", "long-only tilt (active)")] = backtest.long_only_tilt(panel, "attn", sectors, costs=cfg["costs"], min_names=min_n)

    def split_stats(bt):
        r = bt.returns
        ins, oos = r.loc[:split], r.loc[split:].iloc[1:]
        row = {}
        for lab, part in (("IS", ins), ("OOS", oos)):
            st = backtest.performance(part["net"], part["turnover"])
            row[f"{lab} Sharpe"] = st.get("sharpe")
            row[f"{lab} t"] = st.get("t_stat")
            row[f"{lab} ann. ret"] = st.get("ann_return")
        full = backtest.performance(r["net"], r["turnover"])
        row["max DD"] = full.get("max_drawdown")
        row["wkly turnover"] = full.get("avg_weekly_turnover")
        row["gross-net (bp/yr)"] = (r["gross"].mean() - r["net"].mean()) * 52 * 1e4
        if "capacity_usd_median" in bt.stats:
            row["capacity ($m)"] = bt.stats["capacity_usd_median"] / 1e6
        return row

    bt_tab = pd.DataFrame({k: split_stats(v) for k, v in runs.items()}).T
    bt_tab.index.names = ["signal", "portfolio"]
    lines.append("## 7. Backtests (weekly, net of costs; IS = in-sample, OOS = held-out)\n")
    lines.append("Desk long-short: sector-neutral, vol-scaled, beta-hedged to "
                 + ("the equal-weight universe" if market is None else "the Hang Seng Index")
                 + ", no-trade band, unshortable names long-only. Long-only tilt: top third "
                 "inverse-vol vs equal-weight benchmark, so its Sharpe is an information ratio. "
                 "Capacity: median AUM at which the largest weekly trade is 10% of that name's weekly volume.\n")
    lines.append(fmt(bt_tab, 2) + "\n")
    main_bt = runs[("attn", "desk long-short")]
    report.plot_cumulative(main_bt.returns, split, out / "figures" / f"cumulative_{tag}.png",
                           " (synthetic)" if args.synthetic else "")
    lines.append(f"![cumulative](figures/cumulative_{tag}.png)\n")

    (out / f"results_{tag}.md").write_text("\n".join(lines))
    panel.to_csv(ROOT / "data" / f"panel_{tag}.csv")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
