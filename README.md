# Uber Stock Analysis: Time-Series Forecasting and Backtesting

An end-to-end study of Uber Technologies (NYSE: UBER) daily prices from the May 2019 IPO to the end of 2023. The project moves from exploratory analysis and formal time-series diagnostics to a leakage-free walk-forward comparison of eleven forecasting models, covering classical econometrics, gradient boosting and a recurrent neural network, and closes with volatility forecasting and a cost-aware trading backtest.

## Data

| File | Content | Rows |
|:--|:--|--:|
| `data/raw/UBER.csv` | Date, Open, High, Low, Close, Adj Close, Volume | 1,169 |
| `data/raw/QQQ.csv` | Date, Open, High, Low, Close, Dividends, Volume | 1,169 |
