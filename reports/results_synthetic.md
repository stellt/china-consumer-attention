# Results (synthetic data)

Panel: 12 names, 535 weeks, 2016-09-02 to 2026-11-27. In-sample ends 2022-12-31.

## 1. Fama-MacBeth, next-week return

Coefficients are return per 1 cross-sectional s.d.; t-stats use Newey-West SEs. Specs with `flow` use only Connect-eligible HK names.

|                                                     |    coef |   t (NW) |   weeks |   avg names |
|:----------------------------------------------------|--------:|---------:|--------:|------------:|
| ('in-sample', 'consumer attention', 'attn')         |  0.0025 |   2.096  |     331 |          12 |
| ('in-sample', 'investor flow', 'flow')              |  0.0009 |   0.7727 |     331 |          12 |
| ('in-sample', 'horse race', 'attn')                 |  0.0024 |   1.8821 |     331 |          12 |
| ('in-sample', 'horse race', 'flow')                 |  0.0003 |   0.2054 |     331 |          12 |
| ('in-sample', 'attention net of flow', 'flow')      |  0.0011 |   0.8178 |     331 |          12 |
| ('in-sample', 'attention net of flow', 'attn_perp') |  0.0021 |   1.822  |     331 |          12 |
| ('held-out', 'consumer attention', 'attn')          |  0.0024 |   1.77   |     203 |          12 |
| ('held-out', 'investor flow', 'flow')               |  0.0008 |   0.5939 |     203 |          12 |
| ('held-out', 'horse race', 'attn')                  |  0.003  |   2.1179 |     203 |          12 |
| ('held-out', 'horse race', 'flow')                  | -0.0011 |  -0.6316 |     203 |          12 |
| ('held-out', 'attention net of flow', 'flow')       |  0.0003 |   0.1961 |     203 |          12 |
| ('held-out', 'attention net of flow', 'attn_perp')  |  0.0025 |   2.0046 |     203 |          12 |
| ('full', 'consumer attention', 'attn')              |  0.0024 |   2.7314 |     534 |          12 |
| ('full', 'investor flow', 'flow')                   |  0.0009 |   0.9718 |     534 |          12 |
| ('full', 'horse race', 'attn')                      |  0.0027 |   2.7402 |     534 |          12 |
| ('full', 'horse race', 'flow')                      | -0.0002 |  -0.2104 |     534 |          12 |
| ('full', 'attention net of flow', 'flow')           |  0.0008 |   0.7835 |     534 |          12 |
| ('full', 'attention net of flow', 'attn_perp')      |  0.0022 |   2.6154 |     534 |          12 |

Full-sample horse race with controls:

|          |    coef |   t (NW) |
|:---------|--------:|---------:|
| const    |  0.002  |   1.4042 |
| attn     |  0.0027 |   2.7402 |
| flow     | -0.0002 |  -0.2104 |
| ret_1w   |  0.0012 |   1.0458 |
| ret_4w   | -0.0011 |  -0.9934 |
| vol_12w  | -0.0003 |  -0.3208 |
| log_dvol |  0.0004 |   0.4052 |

## 2. Attention coefficient by horizon (full sample)

|    |   coef |      t |
|---:|-------:|-------:|
|  1 | 0.0024 | 2.7314 |
|  2 | 0.0042 | 2.8088 |
|  4 | 0.0047 | 1.8925 |
|  8 | 0.005  | 1.4083 |

![horizon](figures/horizon_synthetic.png)

## 3. Pooled OLS, week fixed effects, SEs clustered by name and week

|          |    coef |       t |
|:---------|--------:|--------:|
| attn     |  0.0019 |  3.4205 |
| ret_1w   |  0.0192 |  1.8698 |
| ret_4w   | -0.0085 | -1.3948 |
| vol_12w  | -0.0697 | -1.1704 |
| log_dvol | -0.0001 | -0.2014 |

## 4. Granger causality, attention → returns, per name (in-sample, BH-adjusted)

| ticker   |   lag |       F |      p |   n |   q_bh | reject_at_q   |
|:---------|------:|--------:|-------:|----:|-------:|:--------------|
| SYN00    |     1 |  0.5941 | 0.4414 | 331 | 0.6621 | False         |
| SYN01    |     1 |  1.9694 | 0.1615 | 331 | 0.621  | False         |
| SYN02    |     1 |  0.9819 | 0.3225 | 331 | 0.6449 | False         |
| SYN03    |     1 |  0.1169 | 0.7327 | 331 | 0.9769 | False         |
| SYN04    |     1 | 13.8589 | 0.0002 | 331 | 0.0028 | True          |
| SYN05    |     1 |  1.3544 | 0.2454 | 331 | 0.621  | False         |
| SYN06    |     1 |  0.0002 | 0.989  | 331 | 0.989  | False         |
| SYN07    |     1 |  0.7102 | 0.4    | 331 | 0.6621 | False         |
| SYN08    |     1 |  1.2798 | 0.2588 | 331 | 0.621  | False         |
| SYN09    |     1 |  0.0328 | 0.8565 | 331 | 0.989  | False         |
| SYN10    |     1 |  6.4774 | 0.0114 | 331 | 0.0683 | True          |
| SYN11    |     1 |  0.0098 | 0.9212 | 331 | 0.989  | False         |

## 5. Is it just earnings news?

**(a) Excluding holding weeks that may contain results** (4.3% of name-weeks dropped; 264 exact dates, 0 statutory windows without an exact date).

|                                               |    coef |   t (NW) |
|:----------------------------------------------|--------:|---------:|
| ('consumer attention', 'all weeks', 'attn')   |  0.0024 |   2.7314 |
| ('consumer attention', 'ex-earnings', 'attn') |  0.0032 |   2.5578 |
| ('horse race', 'all weeks', 'attn')           |  0.0027 |   2.7402 |
| ('horse race', 'all weeks', 'flow')           | -0.0002 |  -0.2104 |
| ('horse race', 'ex-earnings', 'attn')         |  0.0028 |   2.0114 |
| ('horse race', 'ex-earnings', 'flow')         |  0.0003 |   0.2342 |

**(b) Event study: attention in the week before results vs. the [-1,+1] day market-adjusted reaction (CAR).**

240 events. CAR on pre-announcement attention (per 1 s.d.): 29.7 bp (t = 2.42). |CAR| on attention: 7.7 bp (t = 0.51). SEs clustered by month.

| tercile   |    mean |   count |
|:----------|--------:|--------:|
| low       | -0.0021 |      80 |
| mid       | -0.0001 |      80 |
| high      |  0.0008 |      80 |

## 6. New-consumption names vs the rest (full sample)

`attn_x_nc` is the extra attention effect for the 2024-26 new-consumption names. Uses only weeks with at least 3 names in each group.

534 weeks.

|           |   coef |   t (NW) |
|:----------|-------:|---------:|
| attn      | 0.0004 |   0.2736 |
| attn_x_nc | 0.0011 |   0.623  |
| nc        | 0.0031 |   2.3402 |

## 7. Backtests (weekly, net of costs; IS = in-sample, OOS = held-out)

Desk long-short: sector-neutral, vol-scaled, beta-hedged to the equal-weight universe, no-trade band, unshortable names long-only. Long-only tilt: top third inverse-vol vs equal-weight benchmark, so its Sharpe is an information ratio. Capacity: median AUM at which the largest weekly trade is 10% of that name's weekly volume.

|                                           |   IS Sharpe |   IS t |   IS ann. ret |   OOS Sharpe |   OOS t |   OOS ann. ret |   max DD |   wkly turnover |   gross-net (bp/yr) |   capacity ($m) |
|:------------------------------------------|------------:|-------:|--------------:|-------------:|--------:|---------------:|---------:|----------------:|--------------------:|----------------:|
| ('attn', 'desk long-short')               |        0.13 |   0.32 |          0.04 |         1.07 |    2.12 |           0.32 |    -0.66 |            0.66 |              946.19 |          155.7  |
| ('flow', 'desk long-short')               |       -0.8  |  -2.02 |         -0.21 |        -0.05 |   -0.1  |          -0.01 |    -0.89 |            1.33 |             1657.05 |           81.46 |
| ('attn_perp', 'desk long-short')          |        0.1  |   0.24 |          0.03 |         0.99 |    1.96 |           0.3  |    -0.67 |            0.88 |             1179.99 |          119.53 |
| ('attn_4w', 'desk L/S, 4-week rebalance') |       -0.08 |  -0.2  |         -0.02 |         0.78 |    1.55 |           0.24 |    -0.79 |            0.32 |              593.46 |           80.4  |
| ('attn', 'naive tercile L/S')             |        0.06 |   0.14 |          0.02 |         0.91 |    1.8  |           0.25 |    -0.66 |            0.68 |             1008.88 |          nan    |
| ('attn', 'long-only tilt (active)')       |        0.05 |   0.13 |          0.01 |         0.79 |    1.56 |           0.12 |    -0.39 |            0.33 |              345.38 |          nan    |

![cumulative](figures/cumulative_synthetic.png)
