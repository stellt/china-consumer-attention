# Results (live data)

Panel: 29 names, 535 weeks, 2016-09-02 to 2026-11-27. In-sample ends 2022-12-31.

## 1. Fama-MacBeth, next-week return

Coefficients are return per 1 cross-sectional s.d.; t-stats use Newey-West SEs. Specs with `flow` use only Connect-eligible HK names.

|                                             |    coef |   t (NW) |   weeks |   avg names |
|:--------------------------------------------|--------:|---------:|--------:|------------:|
| ('in-sample', 'consumer attention', 'attn') | -0      |  -0.0191 |     108 |     17.1667 |
| ('held-out', 'consumer attention', 'attn')  |  0.0004 |   0.5905 |     203 |     21.5567 |
| ('full', 'consumer attention', 'attn')      |  0.0003 |   0.388  |     311 |     20.0322 |

Full-sample consumer attention with controls:

|          |    coef |   t (NW) |
|:---------|--------:|---------:|
| const    |  0.0007 |   0.3168 |
| attn     |  0.0003 |   0.388  |
| ret_1w   | -0.0007 |  -0.5125 |
| ret_4w   | -0.0009 |  -0.4407 |
| vol_12w  |  0.0001 |   0.0537 |
| log_dvol | -0.0011 |  -1.3776 |

## 2. Attention coefficient by horizon (full sample)

|    |   coef |      t |
|---:|-------:|-------:|
|  1 | 0.0003 | 0.388  |
|  2 | 0.0008 | 0.6709 |
|  4 | 0.0005 | 0.2708 |
|  8 | 0.0025 | 0.8683 |

![horizon](figures/horizon_live.png)

## 3. Pooled OLS, week fixed effects, SEs clustered by name and week

|          |    coef |       t |
|:---------|--------:|--------:|
| attn     | -0.0003 | -0.4255 |
| ret_1w   |  0.0145 |  0.554  |
| ret_4w   | -0.0358 | -1.4028 |
| vol_12w  |  0.0048 |  0.0958 |
| log_dvol |  0.0003 |  0.6228 |

## 4. Granger causality, attention → returns, per name (in-sample, BH-adjusted)

| ticker   |   lag |      F |      p |   n |   q_bh | reject_at_q   |
|:---------|------:|-------:|-------:|----:|-------:|:--------------|
| 0151.HK  |     1 | 0.5433 | 0.4616 | 331 | 0.8619 | False         |
| 0291.HK  |     1 | 0.0878 | 0.7672 | 331 | 0.8619 | False         |
| 0345.HK  |     1 | 2.448  | 0.1187 | 316 | 0.8619 | False         |
| 0520.HK  |     1 | 0.0539 | 0.8165 | 269 | 0.8619 | False         |
| 0590.HK  |     1 | 2.0387 | 0.1561 | 118 | 0.8619 | False         |
| 1361.HK  |     1 | 1.0474 | 0.3097 |  72 | 0.8619 | False         |
| 1368.HK  |     1 | 1.1195 | 0.2912 | 226 | 0.8619 | False         |
| 1458.HK  |     1 | 0.2647 | 0.6074 | 243 | 0.8619 | False         |
| 1929.HK  |     1 | 0.0573 | 0.811  | 331 | 0.8619 | False         |
| 2020.HK  |     1 | 0.5995 | 0.4393 | 331 | 0.8619 | False         |
| 2319.HK  |     1 | 0.4179 | 0.5184 | 331 | 0.8619 | False         |
| 2331.HK  |     1 | 0.2101 | 0.647  | 331 | 0.8619 | False         |
| 3998.HK  |     1 | 0.2796 | 0.5975 | 207 | 0.8619 | False         |
| 6690.HK  |     1 | 0.2195 | 0.6411 |  66 | 0.8619 | False         |
| 6862.HK  |     1 | 1.1572 | 0.2833 | 210 | 0.8619 | False         |
| 9633.HK  |     1 | 0.8217 | 0.3668 | 108 | 0.8619 | False         |
| 9987.HK  |     1 | 0.016  | 0.8996 | 108 | 0.8996 | False         |
| 9992.HK  |     1 | 0.3761 | 0.5412 |  95 | 0.8619 | False         |
| LKNCY    |     1 | 0.0639 | 0.8007 | 177 | 0.8619 | False         |

## 5. Is it just earnings news?

**(a) Excluding holding weeks that may contain results** (18.5% of name-weeks dropped; 213 exact dates, 842 statutory windows without an exact date).

|                                               |   coef |   t (NW) |
|:----------------------------------------------|-------:|---------:|
| ('consumer attention', 'all weeks', 'attn')   | 0.0003 |   0.388  |
| ('consumer attention', 'ex-earnings', 'attn') | 0.0003 |   0.4166 |

**(b) Event study: attention in the week before results vs. the [-1,+1] day market-adjusted reaction (CAR).**

54 events. CAR on pre-announcement attention (per 1 s.d.): 48.3 bp (t = 0.36). |CAR| on attention: -10.5 bp (t = -0.14). SEs clustered by month.

| tercile   |   mean |   count |
|:----------|-------:|--------:|
| low       | 0.0457 |      18 |
| mid       | 0.028  |      18 |
| high      | 0.0228 |      18 |

## 6. New-consumption names vs the rest (full sample)

`attn_x_nc` is the extra attention effect for the 2024-26 new-consumption names. Uses only weeks with at least 3 names in each group.

237 weeks.

|           |    coef |   t (NW) |
|:----------|--------:|---------:|
| attn      |  0.001  |   1.1684 |
| attn_x_nc | -0.0028 |  -1.3046 |
| nc        |  0.0043 |   1.8026 |

## 7. Backtests (weekly, net of costs; IS = in-sample, OOS = held-out)

Desk long-short: sector-neutral, vol-scaled, beta-hedged to the Hang Seng Index, no-trade band, unshortable names long-only. Long-only tilt: top third inverse-vol vs equal-weight benchmark, so its Sharpe is an information ratio. Capacity: median AUM at which the largest weekly trade is 10% of that name's weekly volume.

|                                           |   IS Sharpe |   IS t |   IS ann. ret |   OOS Sharpe |   OOS t |   OOS ann. ret |   max DD |   wkly turnover |   gross-net (bp/yr) |   capacity ($m) |
|:------------------------------------------|------------:|-------:|--------------:|-------------:|--------:|---------------:|---------:|----------------:|--------------------:|----------------:|
| ('attn', 'desk long-short')               |       -0.39 |  -0.56 |         -0.12 |        -1.39 |   -2.75 |          -0.26 |    -0.8  |            1.03 |             2400.87 |            4.48 |
| ('attn_4w', 'desk L/S, 4-week rebalance') |       -0.75 |  -1.07 |         -0.18 |        -0.08 |   -0.16 |          -0.01 |    -0.49 |            0.33 |              961.23 |            3.6  |
| ('attn', 'naive tercile L/S')             |       -0.58 |  -0.84 |         -0.16 |        -0.96 |   -1.9  |          -0.18 |    -0.73 |            0.97 |             2285.82 |          nan    |
| ('attn', 'long-only tilt (active)')       |       -1.05 |  -1.51 |         -0.18 |        -0.51 |   -1.01 |          -0.05 |    -0.46 |            0.47 |              959.82 |          nan    |

![cumulative](figures/cumulative_live.png)
