import numpy as np
import pandas as pd

from uber_forecast import diagnostics as diag


def _white_noise(n=800, seed=0):
    return pd.Series(np.random.default_rng(seed).normal(0, 0.02, n))


def test_stationarity_verdicts():
    noise = _white_noise()
    walk = noise.cumsum()
    table = diag.stationarity_table({"noise": noise, "walk": walk})
    assert table.loc["noise", "verdict"] == "stationary"
    assert table.loc["walk", "verdict"] == "non-stationary"


def test_ljung_box_detects_autocorrelation():
    rng = np.random.default_rng(1)
    e = rng.normal(size=1000)
    ar = pd.Series(np.zeros(1000))
    for t in range(1, 1000):
        ar[t] = 0.6 * ar[t - 1] + e[t]
    assert diag.ljung_box(ar, lags=(5,))["p_value"].iloc[0] < 0.01
    assert diag.ljung_box(_white_noise(), lags=(5,))["p_value"].iloc[0] > 0.01


def test_arch_lm_detects_volatility_clustering():
    rng = np.random.default_rng(2)
    n, r, sigma2 = 2000, np.zeros(2000), np.full(2000, 1e-4)
    for t in range(1, n):
        sigma2[t] = 1e-5 + 0.2 * r[t - 1] ** 2 + 0.75 * sigma2[t - 1]
        r[t] = np.sqrt(sigma2[t]) * rng.normal()
    assert diag.arch_lm_test(pd.Series(r))["p_value"] < 0.01


def test_return_summary_fields():
    summary = diag.return_summary(_white_noise())
    assert {"annualised_volatility", "excess_kurtosis", "jarque_bera_p"} <= set(summary.index)
    assert np.isclose(summary["annualised_volatility"], summary["std_daily"] * np.sqrt(252))


def test_drawdown_and_stl():
    close = pd.Series([10.0, 12.0, 9.0, 13.0])
    assert np.allclose(diag.drawdown(close), [0.0, 0.0, -0.25, 0.0])
    s = pd.Series(np.sin(np.arange(200) * 2 * np.pi / 21) + np.arange(200) * 0.01)
    parts = diag.stl_decompose(s, period=21)
    assert np.allclose(parts["trend"] + parts["seasonal"] + parts["resid"], parts["observed"])
