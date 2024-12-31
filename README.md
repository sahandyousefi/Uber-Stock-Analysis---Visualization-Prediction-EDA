# Uber Stock Analysis: Time-Series Forecasting and Backtesting

An end-to-end study of Uber Technologies (NYSE: UBER) daily prices from the May 2019 IPO to the end of 2023. The project moves from exploratory analysis and formal time-series diagnostics to a leakage-free walk-forward comparison of eleven forecasting models, covering classical econometrics, gradient boosting and a recurrent neural network, and closes with volatility forecasting and a cost-aware trading backtest.

The work started in 2022 as a single exploratory notebook (kept in `notebooks/archive`) and was rebuilt as a tested Python package with a reproducible command line pipeline.

## Highlights

- **Proper time-series framing.** Stationarity (ADF and KPSS), autocorrelation (Ljung-Box), conditional heteroskedasticity (ARCH-LM) and STL decomposition decide the modelling choices instead of defaults.
- **Eleven forecasters behind one interface.** Random walk, historical mean, moving-average momentum, ARIMA with AIC order selection, damped Holt exponential smoothing, AR-GJR-GARCH with Student-t errors, Ridge, Random Forest, XGBoost, LightGBM and an LSTM in PyTorch, plus an ensemble.
- **No look-ahead.** Features use information up to the close of day t only; models are refit on an expanding window and every forecast is made strictly out of sample. Both properties are enforced by unit tests.
- **Statistical evaluation.** Return and price errors, out-of-sample R2, directional accuracy and Diebold-Mariano tests against the random walk.
- **Risk models.** GJR-GARCH, EWMA and rolling-window volatility forecasts compared with the QLIKE loss.
- **Backtest.** Long/flat strategies with transaction costs and optional GARCH volatility targeting, compared with buy and hold.

## Key results (out of sample, 2023)

The models were trained on data up to December 2022 and evaluated on the 249 trading days of 2023, with refits every 21 trading days. Statistical models use the full return history from May 2019; the feature-based models start in February 2020, once the 200-day moving average is available.

| Model | RMSE return (%) | MAE return (%) | OOS R2 | Directional accuracy | Price MAPE (%) | DM stat vs RW | DM p-value |
|:--|--:|--:|--:|--:|--:|--:|--:|
| Random Walk | 2.286 | 1.770 | 0.000 | n/a | 1.764 | n/a | n/a |
| Damped Holt (ETS) | 2.287 | 1.771 | -0.001 | 0.514 | 1.764 | 1.39 | 0.165 |
| Historical Mean | 2.289 | 1.771 | -0.002 | 0.522 | 1.764 | 1.82 | 0.071 |
| XGBoost | 2.289 | 1.767 | -0.003 | 0.538 | 1.761 | 0.32 | 0.748 |
| AR(1)-GJR-GARCH(1,1)-t | 2.298 | 1.779 | -0.010 | 0.450 | 1.771 | 2.96 | 0.003 |
| Random Forest | 2.306 | 1.777 | -0.017 | 0.526 | 1.769 | 1.52 | 0.130 |
| Ensemble (ML mean) | 2.307 | 1.785 | -0.018 | 0.482 | 1.777 | 2.38 | 0.018 |
| Ridge | 2.309 | 1.792 | -0.020 | 0.466 | 1.784 | 3.30 | 0.001 |
| LightGBM | 2.317 | 1.781 | -0.027 | 0.530 | 1.774 | 1.57 | 0.118 |
| MA(21) Return | 2.321 | 1.796 | -0.031 | 0.530 | 1.795 | 0.95 | 0.345 |
| LSTM | 2.333 | 1.813 | -0.041 | 0.458 | 1.802 | 2.93 | 0.004 |
| ARIMA(2,0,2) | 2.341 | 1.802 | -0.048 | 0.470 | 1.796 | 2.28 | 0.024 |

What the numbers say:

1. **The random walk is not beaten on squared error.** No model has a lower RMSE, and the models that differ significantly under the Diebold-Mariano test are worse. For a liquid large-cap stock this is the expected result and matches the weak form of the efficient market hypothesis. Reporting it honestly is more useful than tuning until a test-set number looks good.
2. **Direction is only marginally predictable.** XGBoost is right on 53.8% of days and the tree models cluster around 53%, but with 249 observations none of these hit rates is significantly above 50% (binomial test, p > 0.12).
3. **Volatility is predictable.** Squared returns are strongly autocorrelated and the variance models track the level of risk closely. EWMA had the lowest QLIKE loss in 2023, with GJR-GARCH close behind.

| Strategy (long/flat, 5 bps costs) | Total return | Volatility | Sharpe | Max drawdown | Time in market |
|:--|--:|--:|--:|--:|--:|
| Buy and hold | 142.7% | 36.2% | 2.66 | -19.7% | 100% |
| MA(21) Return | 97.3% | 30.4% | 2.42 | -20.7% | 70% |
| Random Forest | 56.3% | 21.4% | 2.22 | -9.9% | 37% |
| XGBoost | 93.7% | 33.2% | 2.18 | -18.8% | 82% |
| LightGBM | 60.3% | 23.9% | 2.12 | -11.3% | 42% |

2023 was an exceptional year for UBER (+143%), so no timing rule beats buy and hold on return. The Random Forest and LightGBM signals roughly halve the maximum drawdown while staying in the market less than half of the time, which is the more realistic use of weak directional information.

<p align="center">
  <img src="reports/figures/model_rmse.png" width="49%" alt="Out-of-sample RMSE by model">
  <img src="reports/figures/equity_curves.png" width="49%" alt="Equity curves of long/flat strategies">
</p>

## Repository structure

```
.
├── configs/default.yaml          all parameters: dates, features, models, tuning, backtest
├── data/raw/                     UBER and QQQ daily OHLCV, May 2019 to Dec 2023
├── docs/
│   ├── model_notes.md            equations and implementation notes for models, tests and metrics
│   └── feature_reference.md      definition of every engineered feature
├── notebooks/
│   ├── 01_exploratory_analysis.ipynb
│   ├── 02_time_series_diagnostics.ipynb
│   ├── 03_model_comparison_and_backtest.ipynb
│   └── archive/uber_stock_analysis_2022.ipynb
├── reports/
│   ├── figures/                  generated charts
│   └── results/                  generated tables (CSV, JSON)
├── src/uber_forecast/
│   ├── data.py                   loading, validation, alignment, Yahoo Finance download
│   ├── features.py               technical, volatility, market and calendar features
│   ├── diagnostics.py            ADF, KPSS, Ljung-Box, ARCH-LM, Jarque-Bera, STL
│   ├── evaluation.py             walk-forward engine, metrics, Diebold-Mariano, QLIKE
│   ├── backtest.py               positions, costs, volatility targeting, performance
│   ├── plotting.py               report figures
│   ├── pipeline.py               orchestration of every stage
│   ├── cli.py                    command line interface
│   └── models/
│       ├── base.py               Forecaster interface
│       ├── baselines.py          random walk, historical mean, moving average
│       ├── statistical.py        ARIMA, damped Holt (state space)
│       ├── volatility.py         GJR-GARCH, EWMA, rolling variance
│       ├── ml.py                 Ridge, Random Forest, XGBoost, LightGBM, time-series CV tuning
│       └── deep.py               LSTM in PyTorch with early stopping
└── tests/                        pytest suite, including look-ahead and leakage tests
```

## Data

| File | Content | Rows |
|:--|:--|--:|
| `data/raw/UBER.csv` | Date, Open, High, Low, Close, Adj Close, Volume | 1,169 |
| `data/raw/QQQ.csv` | Date, Open, High, Low, Close, Dividends, Volume | 1,169 |

Daily bars from 10 May 2019 (UBER's first trading day) to 29 December 2023. UBER paid no dividends and had no splits in this window. QQQ (Invesco Nasdaq-100 ETF) is the market benchmark; its returns include dividends. Every file is validated on load for missing values, duplicate dates, non-positive prices and OHLC consistency. The data can be refreshed or extended with `uber-forecast download --end YYYY-MM-DD` (requires `yfinance`).

## Methodology

### 1. Problem definition

The target on day t is the next-day log return, `r(t+1) = ln(Close(t+1) / Close(t))`. Price forecasts are recovered as `Close(t) * exp(forecast)`. Working with returns makes the series stationary, makes errors comparable across price levels and turns the random walk into a simple zero-return benchmark.

### 2. Diagnostics

| Series | ADF p-value | KPSS p-value | Conclusion |
|:--|--:|--:|:--|
| Log price | 0.295 | 0.071 | unit root, integrated of order one |
| Log return | < 0.001 | > 0.10 | stationary |

Returns have excess kurtosis of 9.8 and a Jarque-Bera p-value of zero. Ljung-Box tests find small but significant serial correlation at 10 and 21 lags, while squared returns are strongly autocorrelated (Ljung-Box(10) = 298) and the ARCH-LM test rejects constant variance. On the pre-2023 sample the GJR-GARCH leverage coefficient (0.24) dominates the symmetric ARCH term (0.02), so negative shocks raise future volatility far more than positive ones. STL decomposition shows a strong trend in the log price and a negligible monthly seasonal component.

<p align="center">
  <img src="reports/figures/return_distribution.png" width="85%" alt="Return distribution">
</p>
<p align="center">
  <img src="reports/figures/acf_pacf.png" width="85%" alt="ACF and PACF">
</p>

### 3. Features

Forty-six features, all computed from data available at the close of day t:

- **Returns and momentum:** lagged UBER and QQQ log returns (1, 2, 3, 5, 10 days), rolling means over 5 to 63 days, distance to the 10, 50 and 200 day moving averages.
- **Volatility:** rolling standard deviations, a short to long volatility ratio, Parkinson range volatility, ATR, intraday range, 63-day skewness.
- **Technical indicators:** RSI (Wilder), MACD line, signal and histogram scaled by price, Bollinger %B.
- **Microstructure:** overnight gap, open to close return, log volume change and volume z-score.
- **Market exposure:** rolling 63-day beta and correlation to QQQ and 21-day market-adjusted excess return.
- **Calendar:** sine and cosine encodings of weekday and month.

A dedicated test perturbs all prices after a date t and checks that no feature on or before t changes. Exact definitions are listed in [docs/feature_reference.md](docs/feature_reference.md).

### 4. Models

| Family | Model | Notes |
|:--|:--|:--|
| Benchmarks | Random walk, historical mean, MA(21) return | Must be beaten to claim any skill |
| Linear time series | ARIMA(p,0,q) with constant | Order chosen by AIC over p, q in 0 to 3 at every refit |
| Exponential smoothing | Damped additive trend on log price | State-space form so the filter can be updated without refitting |
| Volatility | AR(1)-GJR-GARCH(1,1) with Student-t errors | Conditional mean used as return forecast, variance used for risk |
| Linear ML | Ridge on standardised features | Penalty tuned with time-series cross-validation |
| Tree ensembles | Random Forest, XGBoost, LightGBM | Shallow trees and strong regularisation; boosting tuned by grid search |
| Deep learning | LSTM (PyTorch) | 20-day windows of 10 features, Huber loss, AdamW, early stopping on a chronological validation split |
| Combination | Ensemble (mean of Ridge, XGBoost, LightGBM, LSTM) | Simple forecast averaging |

Equations and training details are in [docs/model_notes.md](docs/model_notes.md). Hyperparameters for Ridge, XGBoost and LightGBM are tuned once on pre-2023 data with a four-fold expanding `TimeSeriesSplit`; the test year is never used for tuning. Selected values are written to `reports/results/tuned_params.json`.

### 5. Evaluation protocol

An expanding-window walk-forward over 2023. At the start of each block of 21 trading days (63 for the LSTM) the model is refit on every observation whose target was already known, and then produces one-step-ahead forecasts for each day of the block using only information up to that day. Statistical models keep their parameters fixed inside a block but update their filtered state daily. Accuracy is reported on returns and on prices, and the Diebold-Mariano test with the Harvey-Leybourne-Newbold small-sample correction compares every model with the random walk.

### 6. Volatility forecasting

| Model | Volatility RMSE | QLIKE |
|:--|--:|--:|
| EWMA (lambda = 0.94) | 0.0157 | 1.364 |
| AR(1)-GJR-GARCH(1,1)-t | 0.0172 | 1.388 |
| Rolling 21-day | 0.0160 | 1.435 |

QLIKE is used as the main loss because it remains consistent when the squared return is a noisy proxy for true variance.

<p align="center">
  <img src="reports/figures/volatility_forecasts.png" width="85%" alt="Volatility forecasts">
</p>

### 7. Backtest

Each forecast is turned into a long position when the predicted return is positive and a flat position otherwise. Costs of 5 basis points are charged on every unit of turnover. A second variant scales positions by the GARCH volatility forecast towards a 35% annual target, never using leverage. Reported statistics are total return, CAGR, volatility, Sharpe, Sortino, maximum drawdown, Calmar, exposure, hit rate and annual turnover (`reports/results/backtest_*.csv`).

## Getting started

```bash
git clone https://github.com/sahandyousefi/Uber-Stock-Analysis---Visualization-Prediction-EDA.git
cd Uber-Stock-Analysis---Visualization-Prediction-EDA
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pip install -e .
```

Run the full pipeline (diagnostics, tuning, walk-forward forecasts, volatility models, backtest):

```bash
uber-forecast run
```

Run only part of it:

```bash
uber-forecast diagnostics
uber-forecast forecast --models random_walk arima lightgbm lstm
uber-forecast forecast --no-tuning
uber-forecast download --end 2024-06-28
```

The full run takes about a minute and a half on a laptop CPU. All randomness is seeded, so results are reproducible. Shortcuts are available through `make install`, `make run`, `make test` and `make notebooks`.

## Configuration

Everything lives in `configs/default.yaml`: sample dates, test start, refit frequency, feature windows, model hyperparameters, tuning grid, cost and volatility target. A different file can be passed with `uber-forecast --config path/to/config.yaml run`.

## Testing

```bash
pytest
```

The suite covers data validation, indicator correctness (RSI bounds and extremes, beta recovery, Bollinger %B), the absence of look-ahead in features, the absence of leakage in the walk-forward loop, every model on synthetic data, GARCH forecasts that ignore future data, metric definitions, the Diebold-Mariano test, the backtest accounting, statistical tests on simulated series with known properties, figure generation, the CLI parser and an end-to-end pipeline run on the bundled data.

## Limitations and next steps

- A single test year in a strong bull market is a small sample for judging trading rules. A longer walk-forward that includes 2024 and other tickers would give a more reliable picture.
- Only price, volume and one market index are used. Earnings dates, options-implied volatility, analyst revisions and news sentiment are natural extensions.
- Forecasts are point estimates. Quantile regression or conformal prediction intervals would make the output more useful for risk management.
- Transaction costs are a flat rate; slippage, borrowing costs and market impact are ignored.

## Author

**Sahand Yousefi**, Data Scientist
GitHub: [sahandyousefi](https://github.com/sahandyousefi)

## License

Released under the MIT License. See [LICENSE](LICENSE).
