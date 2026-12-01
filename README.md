# Retail Attention and Returns in China's "New Consumption" Stocks

**Does online attention predict the returns of China's retail-driven consumer brands?**
This repo builds a weekly attention factor for 45 Hong Kong and US-listed Chinese
consumer brands, from Chow Tai Fook and Anta to the 2024-26 "new consumption" names
(Pop Mart, Laopu Gold, Mixue, Mao Geping, Chagee), using open, licence-clean
alternative data. It then tests the factor the way a systematic equity
desk would: with point-in-time timing, Fama-MacBeth cross-sectional regressions,
per-name Granger tests with false-discovery control, and a cost-aware long-short
backtest scored on a held-out sample.

> **Status:** the pipeline and test suite are done and have been validated on simulated
> data with a planted effect (see [Validation](#validation-on-simulated-data)).
> Live results go in `reports/results_live.md` after `make live`.

## Why this universe

The 2024–25 "new consumption" rally in China (Pop Mart's Labubu, Laopu Gold, Mixue,
Mao Geping) was driven by social-media virality and a retail-heavy shareholder base.
The market is a natural place to test the attention hypothesis of
[Barber & Odean (2008)](https://doi.org/10.1093/rfs/hhm079) and
[Da, Engelberg & Gao (2011)](https://doi.org/10.1111/j.1540-6261.2011.01679.x).
Their prediction: attention shocks bring in retail buying, which pushes prices up
in the short run and partly reverses afterwards.

The universe is 45 consumer-facing brands listed in HK or the US (one line per
company), with the inclusion rule written in `config/universe.yaml` and fixed
*before* any returns were examined. Internet platforms, autos, education and pharma
are excluded. The 15 "new consumption" names are flagged and tested as a subgroup.
Each week a name is eligible only if it has passed 13 weeks since IPO, trades at
least US$1m a day (trailing median) and closes above 1 unit of local currency. All
three filters use only past data, so the panel is unbalanced by design. Shortability
comes from HKEX's designated short-selling list.

## Hypotheses (stated before seeing live results)

| | Hypothesis | Test |
|---|---|---|
| H1 | Abnormal attention at week *t* predicts higher returns over *t*→*t*+1 | Fama-MacBeth slope on `attn` > 0, controlling for reversal, momentum, volatility, liquidity |
| H2 | The effect partly reverses within 2 months | Cumulative coefficient at 8w < peak coefficient |
| H3 | The signal survives realistic HK trading costs out of sample | Net Sharpe and t-stat of the sector-neutral, hedged long-short in 2023+ |
| H4 | Southbound inflows predict returns (mainland money moves prices) | Fama-MacBeth slope on `flow` > 0 |
| H5 | Consumer attention carries information beyond flows | Slope on `attn_perp` (attention net of same-week flow) > 0 in the horse race |

## Data

| Source | What it measures | Access | Module |
|---|---|---|---|
| Wikipedia pageviews (en + zh) | Global / HK / Taiwan interest in the brand | Free public API, CC0; titles found via Wikidata | `wikipedia.py`, `wiki_titles.py` |
| GDELT news volume | Media coverage, incl. machine-translated Chinese press, per million articles monitored | Free DOC 2.0 API, daily from 2017 | `gdelt.py` |
| Google Trends | Overseas search interest | Manual CSV export (official API in limited alpha) | `search_index.py` |
| Southbound Stock Connect holdings | Mainland investors' ownership (% of issued shares) of each HK stock | Tushare `hk_hold` (free account, `TUSHARE_TOKEN`) or CSVs from HKEX's shareholding search | `southbound.py` |
| Yahoo Finance | Adjusted daily close and volume | `yfinance` | `prices.py` |
| Results-announcement dates | Earnings events, to separate attention from earnings news | Hand-checked HKEXnews CSVs, then Yahoo; HK Listing Rule deadlines as a fallback | `earnings.py` |
| RedNote / Baidu Index | Mainland consumer buzz | Hand-collected only (no public API; RedNote's terms forbid scraping), optional case study | `data/manual/` |

The first four split into two kinds of signal. **Consumer attention** (pageviews,
news, search) measures people noticing the brand. **Investor flow** (Southbound
holdings) measures mainland money buying the stock. Southbound holdings dated
Friday *t* are only published after that close, so they enter with a one-week lag.

All data is legally obtainable. That's deliberate: data provenance is the first
question any alt-data team asks. Google Trends and Baidu Index are rescaled on
every pull, so `search_index.py` averages repeated pulls and stitches overlapping
windows by their overlap ratio (unit-tested).

## Method

**Timing (no look-ahead).** Pageviews are UTC days, and HK closes at 08:00 UTC.
Attention is aggregated over weeks ending **Thursday** UTC, which is complete before
Friday's HK open. It is labelled by the following Friday *t*. Positions are taken at
Friday *t*'s close and held to Friday *t*+1. `test_no_lookahead` scrambles all data
after a cutoff and checks that no earlier signal changes. Mutating the code to use
Friday-ending weeks makes that test fail.

**Two signals.**
* *Consumer attention* (`attn`). For each source (Wikipedia en, Wikipedia zh, news,
  search), abnormal attention is `ASVI = log(views_t) − log(median(views_{t−1..t−8}))`
  (Da, Engelberg & Gao). It is z-scored on the name's own trailing 52 weeks, then
  averaged across the sources available that week. Log ratios make a niche brand and a
  mega-brand comparable, and the median baseline isn't moved by past spikes.
* *Investor flow* (`flow`). The weekly change in Southbound ownership (% of issued
  shares), lagged one week for publication and z-scored on the name's own past. It
  only exists for Connect-eligible HK names.
* *Attention net of flow* (`attn_perp`). The residual from regressing `attn` on `flow`
  separately in each week's cross-section: the buzz the money hasn't reacted to yet.
  It uses only week-*t* data. A unit test checks that it is uncorrelated with `flow`
  in every week.

Sources aren't weighted by past predictive power. With about 40 names, learned weights
would mostly fit noise.

**Tests.**
1. **Fama-MacBeth** weekly cross-sections with Newey-West t-stats (lags ≥ horizon for
   overlapping returns). Regressors are standardised each week, so slopes read as
   return per 1 s.d. of attention.
2. **Horizon profile** at 1, 2, 4 and 8 weeks to separate price pressure from information.
3. **Pooled OLS** with week fixed effects and two-way clustered SEs as a robustness check.
4. **Per-name Granger causality** with BIC lag selection and Benjamini-Hochberg FDR
   control (45 names tested at 5% would flag about two by chance alone).
5. **Is it just earnings news?** (a) Re-run the regressions without any holding week
   that may contain a results announcement. That means an exact date in the week, or,
   where no exact date exists, the month before the HK Listing Rules deadline (3 months
   after year end for annual results, 2 months after half-year end for interims).
   `reports/earnings_coverage.csv` shows how many periods have exact dates.
   (b) Event study: regress the [-1,+1] day market-adjusted announcement return (CAR)
   on attention measured the week *before*. A positive CAR slope means attention
   anticipated good news (information). A positive |CAR| slope on its own means
   attention flags big surprises either way. SEs are clustered by month.
6. **New-consumption subgroup**: an `attn × new_consumption` interaction tests whether
   the effect is stronger for the 2024-26 names.
7. **Backtests**, one per signal, all weekly and net of costs:
   * *Desk long-short (headline).* Target weights ∝ sector-neutral signal z-score ÷
     12-week volatility, re-demeaned so each sector is dollar-neutral, at 2× gross.
     Names off HKEX's short-sale list are long-only. Residual market beta (trailing
     52-week betas) is hedged with the Hang Seng Index. A no-trade band skips small
     rebalances to cut turnover.
   * *Slow version*: the same desk book on `attn_4w` (trailing 4-week mean of the
     signal), re-targeted every 4 weeks. It was added after the first live run showed
     ~100% weekly turnover. The 4-week choice was fixed before looking at its results,
     and both versions are reported.
   * *Naive tercile long-short*, as a baseline that shows what sector-neutrality and
     hedging change.
   * *Long-only tilt*: top third by signal, inverse-vol weighted, against an
     equal-weight benchmark. Its Sharpe is an information ratio, and it shows the result
     doesn't rely on shorting hard-to-borrow HK names.
   * *Costs*: 10 bp commission and slippage plus 10 bp HK stamp duty each way, 300 bp/yr
     borrow, and 1 bp for index hedge trades.
   * *Capacity*: the AUM at which the week's largest trade hits 10% of that name's
     weekly dollar volume (median across weeks).

   In-sample ends 2022-12-31. 2023+ is held out and never used for any design choice.

## Validation on simulated data

`python scripts/run_pipeline.py --synthetic` runs the whole pipeline on a simulated
panel: 12 names, viral attention jumps, and a planted next-week effect. The tests check that

* Fama-MacBeth recovers the planted effect (t > 2) and finds nothing when none is planted;
* no signal uses future data;
* the backtest is dollar-neutral and every week is charged costs;
* Trends window stitching recovers the true series.

On simulated data, per-name Granger tests miss an effect that the pooled cross-section
detects easily. That's a useful reminder of how little power 12 single-name tests have,
and it's why Fama-MacBeth is the headline estimator.

![synthetic backtest](reports/figures/cumulative_synthetic.png)

## Run it

```bash
pip install -r requirements.txt
make test        # 28 unit tests, no network
make synthetic   # full pipeline on simulated data
make wiki        # look up Wikipedia titles via Wikidata -> config/wiki_candidates.yaml (review!)
echo YOUR_TOKEN > .tushare_token   # optional, for Southbound holdings (git-ignored)
make live        # fetch live data and write reports/results_live.md (a few minutes; cached after)
```

## Limitations

* **Modest cross-section.** About 30 eligible names before 2023 and 45 now. Tercile portfolios
  hold roughly 10 to 15 names a side, so single-name shocks still matter.
* **Shortability is a snapshot.** The HKEX designated list is from Sep 2026, not point in time.
* **Wikipedia ≠ Chinese retail.** zh-Wikipedia is blocked in mainland China, so en/zh
  pageviews mostly capture global and HK attention. Baidu Index and RedNote counts fill this gap.
* **Survivorship.** The universe is drawn from brands that are known today. A strict
  point-in-time universe would use historical index membership.
* **Regime dependence.** The held-out window includes the Labubu boom and correction.
  Results should be read against that one episode, not as a stable premium.

## Repo layout

```
config/universe.yaml        45 names, eligibility rules, cost assumptions
config/attention_sources.yaml  GDELT queries and Wikipedia titles per ticker
src/attnfactor/data/        wikipedia.py, wiki_titles.py, gdelt.py, southbound.py, earnings.py,
                            search_index.py, prices.py, synthetic.py
src/attnfactor/features.py  weekly timing, ASVI, z-scores, panel construction
src/attnfactor/models.py    Fama-MacBeth, pooled FE, Granger + BH-FDR
src/attnfactor/backtest.py  long-short with HK costs, performance stats
scripts/run_pipeline.py     end-to-end run -> reports/
tests/                      look-ahead, estimator recovery, costs, stitching
```
