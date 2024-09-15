import numpy as np
import pandas as pd

from uber_forecast import plotting


def test_eda_figures_are_written(tmp_path, frame):
    plotting.set_style()
    paths = [
        plotting.price_overview(frame, tmp_path / "price.png"),
        plotting.return_distribution(frame["log_return"], tmp_path / "dist.png"),
        plotting.rolling_risk(frame, tmp_path / "risk.png"),
        plotting.acf_pacf(frame["log_return"], tmp_path / "acf.png", lags=10),
    ]
    for path in paths:
        assert path.exists() and path.stat().st_size > 0


def test_model_figures_are_written(tmp_path, frame):
    idx = frame.index[-30:-1]
    actual = frame["log_return"].shift(-1).loc[idx]
    forecasts = pd.DataFrame({"Random Walk": 0.0, "Model": actual * 0.1}, index=idx)
    metrics = pd.DataFrame({"rmse_ret": [0.02, 0.021]}, index=["Random Walk", "Model"])
    plotting.forecast_vs_actual(frame["close"], actual, forecasts, tmp_path / "fc.png")
    plotting.metric_bars(metrics, tmp_path / "bars.png")
    curves = pd.DataFrame({"Buy & Hold": np.linspace(1, 1.2, 29), "Model": np.linspace(1, 1.1, 29)}, index=idx)
    plotting.equity_curves(curves, tmp_path / "eq.png")
    assert len(list(tmp_path.glob("*.png"))) == 3
