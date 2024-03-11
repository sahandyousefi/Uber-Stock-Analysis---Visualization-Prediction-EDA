# Feature Reference

All 46 features produced by `uber_forecast.features.build_features`. Each value on day t uses prices up to and including the close of day t. `r` is the UBER daily log return, `m` is the QQQ daily log return including dividends, `C`, `O`, `H`, `L` and `V` are close, open, high, low and volume.

## Lagged returns

| Feature | Definition |
|:--|:--|
| `ret_lag_k`, k in 1, 2, 3, 5, 10 | `r(t - k + 1)`; `ret_lag_1` is today's return |
| `bench_ret_lag_k`, k in 1, 2, 3, 5, 10 | `m(t - k + 1)` |

## Rolling return statistics

| Feature | Definition |
|:--|:--|
| `ret_mean_w`, w in 5, 10, 21, 63 | Mean of `r` over the last w days |
| `ret_std_w`, w in 5, 10, 21, 63 | Standard deviation of `r` over the last w days |
| `bench_ret_mean_w`, w in 5, 10, 21, 63 | Mean of `m` over the last w days |
| `ret_skew_63` | Sample skewness of `r` over 63 days |
| `vol_ratio_5_63` | `ret_std_5 / ret_std_63`, short-term against long-term volatility |
| `parkinson_vol_21` | `sqrt(mean(ln(H / L)^2) / (4 ln 2))` over 21 days |

## Trend

| Feature | Definition |
|:--|:--|
| `close_to_sma_w`, w in 10, 50, 200 | `C / SMA_w(C) - 1` |

## Technical indicators

| Feature | Definition |
|:--|:--|
| `rsi_14` | Relative Strength Index with Wilder smoothing over 14 days, scaled to 0 to 1 |
| `macd`, `macd_signal`, `macd_hist` | EMA(12) - EMA(26) of the close, its EMA(9) signal and their difference, all divided by the close |
| `bb_percent_b` | `(C - lower) / (upper - lower)` for 20-day Bollinger bands at two standard deviations |
| `atr_14_pct` | 14-day Average True Range divided by the close |

## Intraday and volume

| Feature | Definition |
|:--|:--|
| `intraday_range` | `(H - L) / C` |
| `close_open_ret` | `ln(C / O)` |
| `gap_ret` | `ln(O / C(t-1))`, the overnight gap |
| `volume_change` | `ln V(t) - ln V(t-1)` |
| `volume_z_21` | z-score of `ln V` against its 21-day mean and standard deviation |

## Market exposure

| Feature | Definition |
|:--|:--|
| `beta_qqq` | `cov(r, m) / var(m)` over 63 days |
| `corr_qqq` | Correlation of `r` and `m` over 63 days |
| `excess_ret_21` | 21-day sum of `r - beta_qqq * m` |

## Calendar

| Feature | Definition |
|:--|:--|
| `dow_sin`, `dow_cos` | `sin` and `cos` of `2 pi weekday / 5` |
| `month_sin`, `month_cos` | `sin` and `cos` of `2 pi (month - 1) / 12` |

## Target

`target` on row t is `r(t + 1)`, the log return of the next trading day. Rows with any missing feature, which come from the 200-day moving average warm-up, and the final row without a next-day return are dropped by `make_supervised`.
