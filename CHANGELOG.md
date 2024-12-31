# Changelog

All notable changes to this project are documented here. The project follows semantic versioning.

## 1.0.0

- Full documentation: README with results, model notes and feature reference.
- Version 1.0.0 of the package and command line interface.

## 0.9.0

- End-to-end pipeline and `uber-forecast` command line interface with `run`, `forecast`, `diagnostics` and `download` commands.
- Generated report figures and result tables under `reports/`.
- Model comparison and backtest notebook.

## 0.8.0

- Vectorised backtest with transaction costs, volatility targeting and performance statistics.
- Plotting module for all report figures.

## 0.7.0

- LSTM forecaster in PyTorch with chronological early stopping.
- Model registry that builds every forecaster from the config.

## 0.6.0

- Ridge, Random Forest, XGBoost and LightGBM forecasters.
- Hyperparameter tuning with expanding time-series cross-validation on pre-test data.

## 0.5.0

- ARIMA with AIC order selection and damped trend exponential smoothing.
- GJR-GARCH, EWMA and rolling volatility models with walk-forward variance forecasts.

## 0.4.0

- Forecaster interface and naive benchmarks.
- Walk-forward evaluation engine, accuracy metrics and the Diebold-Mariano test.

## 0.3.0

- Statistical diagnostics: ADF, KPSS, Ljung-Box, ARCH-LM, Jarque-Bera and STL.
- Exploratory analysis and time-series diagnostics notebooks.

## 0.2.0

- Feature engineering: lagged returns, rolling statistics, technical indicators, volume, market beta and calendar features.
- Tests that guard against look-ahead in features.

## 0.1.0

- Repository restructured as a Python package; the 2022 notebook moved to `notebooks/archive`.
- UBER and QQQ daily data from May 2019 to December 2023 with validation on load.
- YAML configuration.
