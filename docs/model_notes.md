# Model Notes

Technical reference for the models, tests and metrics implemented in `src/uber_forecast`. Notation: `P(t)` is the close on trading day t, `r(t) = ln P(t) - ln P(t-1)` is the daily log return and every forecast of `r(t+1)` uses information up to the close of day t only.

## Forecasting setup

All forecasters implement the same interface (`models/base.py`):

- `fit(X, y, returns)` receives the feature rows and targets of the training window and the realised return series up to the forecast origin.
- `predict(X, returns)` receives the feature rows of the forecast dates and the returns up to the last of those dates, and returns one forecast per row.

This lets feature-based learners and univariate time-series models share one walk-forward engine without either one seeing future data.

## Benchmarks

**Random walk.** `E[r(t+1)] = 0`, so the price forecast is today's close. Under weak-form market efficiency this is the forecast to beat.

**Historical mean.** `E[r(t+1)] = mean(r(1..t))`, a random walk with drift.

**Moving average of returns.** `E[r(t+1)] = mean(r(t-20..t))`, a one-month time-series momentum rule.

## ARIMA

An ARMA(p, q) model with constant is fitted to log returns, which is an ARIMA(p, 1, q) model for the log price:

```
r(t) = c + phi_1 r(t-1) + ... + phi_p r(t-p) + e(t) + theta_1 e(t-1) + ... + theta_q e(t-q)
```

The order is chosen by AIC over p, q in {0, 1, 2, 3} at every refit. Parameters are estimated by exact maximum likelihood in state-space form (statsmodels). Inside a walk-forward block the parameters stay fixed and the Kalman filter is re-run on the extended sample (`results.apply`), so each one-step forecast uses all returns up to its origin.

## Damped trend exponential smoothing

Holt's linear method with a damped additive trend on the log price `l(t) = ln P(t)`:

```
level(t) = alpha y(t) + (1 - alpha)(level(t-1) + phi trend(t-1))
trend(t) = beta (level(t) - level(t-1)) + (1 - beta) phi trend(t-1)
forecast(t+1) = level(t) + phi trend(t)
```

The return forecast is `forecast(t+1) - l(t)`. The damping factor `phi < 1` keeps the model from extrapolating short-lived trends. The state-space implementation is used so that filtered states can be updated daily without re-estimation.

## GJR-GARCH with Student-t innovations

Mean and variance equations, with returns scaled to percent for numerical stability:

```
r(t)       = mu + a r(t-1) + e(t),          e(t) = sigma(t) z(t),  z(t) ~ standardised Student-t(nu)
sigma2(t)  = omega + alpha e(t-1)^2 + gamma e(t-1)^2 1[e(t-1) < 0] + beta sigma2(t-1)
```

`gamma` captures the leverage effect: a negative shock raises next-day variance by `alpha + gamma` times its square, a positive one only by `alpha`. Persistence is `alpha + gamma / 2 + beta` and the half-life of a variance shock is `ln(0.5) / ln(persistence)` days. Parameters are estimated by maximum likelihood (`arch` package) at each refit and then fixed while the variance recursion runs forward through the block.

The conditional mean is used as a return forecast and the conditional variance as a risk forecast.

## Volatility benchmarks

**EWMA (RiskMetrics).** `sigma2(t+1) = lambda sigma2(t) + (1 - lambda) r(t)^2` with `lambda = 0.94`.

**Rolling variance.** Sample variance of the last 21 daily returns.

## Regularised linear model

Ridge regression on standardised features minimises `||y - X b||^2 + alpha ||b||^2`. With low signal to noise in daily returns, cross-validation picks a large penalty, which shrinks the forecasts towards the mean return.

## Tree ensembles

**Random Forest.** 500 trees of depth at most 4, at least 25 samples per leaf and half of the features considered at each split. Averaging many decorrelated shallow trees reduces variance.

**XGBoost and LightGBM.** Gradient boosted trees with shallow learners, row and column subsampling and L2 leaf penalties. The tuned configurations use a learning rate of 0.01 and 200 trees, i.e. a strongly regularised ensemble.

Hyperparameters are selected once on pre-test data with an expanding `TimeSeriesSplit` (four folds), scoring mean squared error. The test year is never seen during tuning.

## LSTM

A single-layer LSTM with 16 hidden units reads a 20-day window of 10 standardised features (own and market returns, gap, intraday range, volume change and z-score, 21-day volatility, RSI and distance to the 50-day average). The last hidden state passes through dropout and a two-layer head to a scalar forecast of the standardised next-day return.

Training details:

- Huber loss, which is less sensitive to the fat tails of daily returns than squared error.
- AdamW with weight decay `1e-4`, learning rate `1e-3`, batch size 32 and gradient clipping at norm 1.
- The last 15% of training windows, in time order, are held out for early stopping with patience 10.
- The network is refit every 63 trading days. Seeds are fixed for reproducibility.

## Forecast combination

The ensemble forecast is the equal-weighted mean of Ridge, XGBoost, LightGBM and LSTM forecasts. Simple averages are hard to beat in forecast combination because estimated weights are noisy.

## Evaluation metrics

| Metric | Definition |
|:--|:--|
| RMSE, MAE | Root mean squared and mean absolute error of the return forecast |
| Price RMSE, MAPE | Errors after converting forecasts to prices, `P(t) exp(forecast)` |
| Out-of-sample R2 | `1 - sum (r - f)^2 / sum r^2`, relative to a zero forecast (Campbell and Thompson, 2008) |
| Directional accuracy | Share of days with `sign(f) = sign(r)`, undefined for an all-zero forecast |
| QLIKE | `mean(r^2 / h - ln(r^2 / h) - 1)` for a variance forecast `h`, robust to noise in `r^2` as a volatility proxy (Patton, 2011) |

## Diebold-Mariano test

For loss differential `d(t) = e1(t)^2 - e2(t)^2` the statistic is `mean(d) / sqrt(LRV(d) / n)`, where the long-run variance uses `h - 1` autocovariances for an h-step forecast. The Harvey, Leybourne and Newbold (1997) correction multiplies it by `sqrt((n + 1 - 2h + h(h - 1) / n) / n)` and compares it with a Student-t distribution with `n - 1` degrees of freedom. A positive statistic means model 1 has the larger loss.

## Backtest accounting

The position held from the close of t to the close of t+1 is 1 if the forecast of `r(t+1)` exceeds the threshold and 0 otherwise. Daily net return is `position(t) (exp(r(t+1)) - 1) - cost |position(t) - position(t-1)|` with a cost of 5 basis points. In the volatility-targeted variant the position is multiplied by `min(1, target / forecast volatility)` with an annual target of 35%.

Reported statistics: total return, CAGR, annualised volatility, Sharpe and Sortino ratios (zero risk-free rate), maximum drawdown, Calmar ratio, exposure, hit rate on active days and annual turnover.

## References

- Campbell, J. Y. and Thompson, S. B. (2008). Predicting excess stock returns out of sample. Review of Financial Studies, 21(4).
- Diebold, F. X. and Mariano, R. S. (1995). Comparing predictive accuracy. Journal of Business and Economic Statistics, 13(3).
- Glosten, L. R., Jagannathan, R. and Runkle, D. E. (1993). On the relation between the expected value and the volatility of the nominal excess return on stocks. Journal of Finance, 48(5).
- Harvey, D., Leybourne, S. and Newbold, P. (1997). Testing the equality of prediction mean squared errors. International Journal of Forecasting, 13(2).
- Hyndman, R. J. and Athanasopoulos, G. (2021). Forecasting: Principles and Practice, 3rd edition. OTexts.
- Patton, A. J. (2011). Volatility forecast comparison using imperfect volatility proxies. Journal of Econometrics, 160(1).
