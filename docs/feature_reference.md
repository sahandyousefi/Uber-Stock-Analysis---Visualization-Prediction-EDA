# Feature Reference

All 46 features produced by `uber_forecast.features.build_features`. Each value on day t uses prices up to and including the close of day t. `r` is the UBER daily log return, `m` is the QQQ daily log return including dividends, `C`, `O`, `H`, `L` and `V` are close, open, high, low and volume.

## Lagged returns

| Feature | Definition |
|:--|:--|
| `ret_lag_k`, k in 1, 2, 3, 5, 10 | `r(t - k + 1)`; `ret_lag_1` is today's return |
| `bench_ret_lag_k`, k in 1, 2, 3, 5, 10 | `m(t - k + 1)` |
