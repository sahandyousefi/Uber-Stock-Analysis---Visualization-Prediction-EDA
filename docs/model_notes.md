# Model Notes

Technical reference for the models, tests and metrics implemented in `src/uber_forecast`. Notation: `P(t)` is the close on trading day t, `r(t) = ln P(t) - ln P(t-1)` is the daily log return and every forecast of `r(t+1)` uses information up to the close of day t only.

## Forecasting setup

All forecasters implement the same interface (`models/base.py`):
