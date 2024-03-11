# Uber Stock Analysis: Time-Series Forecasting and Backtesting

An end-to-end study of Uber Technologies (NYSE: UBER) daily prices from the May 2019 IPO to the end of 2023. The project moves from exploratory analysis and formal time-series diagnostics to a leakage-free walk-forward comparison of eleven forecasting models, covering classical econometrics, gradient boosting and a recurrent neural network, and closes with volatility forecasting and a cost-aware trading backtest.

## Data

| File | Content | Rows |
|:--|:--|--:|
| `data/raw/UBER.csv` | Date, Open, High, Low, Close, Adj Close, Volume | 1,169 |
| `data/raw/QQQ.csv` | Date, Open, High, Low, Close, Dividends, Volume | 1,169 |

Daily bars from 10 May 2019 (UBER's first trading day) to 29 December 2023. UBER paid no dividends and had no splits in this window. QQQ (Invesco Nasdaq-100 ETF) is the market benchmark; its returns include dividends. Every file is validated on load for missing values, duplicate dates, non-positive prices and OHLC consistency. The data can be refreshed or extended with `uber-forecast download --end YYYY-MM-DD` (requires `yfinance`).

## Methodology

### 1. Problem definition

The target on day t is the next-day log return, `r(t+1) = ln(Close(t+1) / Close(t))`. Price forecasts are recovered as `Close(t) * exp(forecast)`. Working with returns makes the series stationary, makes errors comparable across price levels and turns the random walk into a simple zero-return benchmark.

### 3. Features

Forty-six features, all computed from data available at the close of day t:
