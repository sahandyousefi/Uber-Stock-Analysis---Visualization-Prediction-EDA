"""Statistical diagnostics for price and return series."""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.diagnostic import acorr_ljungbox, het_arch
from statsmodels.tsa.seasonal import STL
from statsmodels.tsa.stattools import adfuller, kpss


def adf_test(series: pd.Series) -> dict:
    """Augmented Dickey-Fuller test; the null hypothesis is a unit root."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FutureWarning)
        stat, pvalue, lags, nobs, crit, _ = adfuller(series.dropna(), autolag="AIC")
    return {"test": "ADF", "statistic": stat, "p_value": pvalue, "lags": lags, "crit_5pct": crit["5%"]}


def kpss_test(series: pd.Series) -> dict:
    """KPSS test; the null hypothesis is level stationarity."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        stat, pvalue, lags, crit = kpss(series.dropna(), regression="c", nlags="auto")
    return {"test": "KPSS", "statistic": stat, "p_value": pvalue, "lags": lags, "crit_5pct": crit["5%"]}


def stationarity_table(series: dict[str, pd.Series]) -> pd.DataFrame:
    """ADF and KPSS results for several series, with a joint verdict."""
    rows = []
    for name, s in series.items():
        adf, kp = adf_test(s), kpss_test(s)
        verdict = "stationary" if adf["p_value"] < 0.05 and kp["p_value"] > 0.05 else "non-stationary"
        rows.append(
            {
                "series": name,
                "adf_stat": adf["statistic"],
                "adf_p": adf["p_value"],
                "kpss_stat": kp["statistic"],
                "kpss_p": kp["p_value"],
                "verdict": verdict,
            }
        )
    return pd.DataFrame(rows).set_index("series")


def ljung_box(series: pd.Series, lags: tuple[int, ...] = (5, 10, 21)) -> pd.DataFrame:
    """Ljung-Box test for serial correlation at several lags."""
    out = acorr_ljungbox(series.dropna(), lags=list(lags))
    out.index.name = "lag"
    return out.rename(columns={"lb_stat": "statistic", "lb_pvalue": "p_value"})


def arch_lm_test(series: pd.Series, lags: int = 10) -> dict:
    """Engle's ARCH-LM test for conditional heteroskedasticity."""
    x = series.dropna()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FutureWarning)
        lm, lm_p, f, f_p = het_arch(x - x.mean(), nlags=lags)
    return {"test": "ARCH-LM", "lags": lags, "statistic": lm, "p_value": lm_p}


def return_summary(returns: pd.Series, periods: int = 252) -> pd.Series:
    """Descriptive statistics of daily log returns."""
    r = returns.dropna()
    jb_stat, jb_p = stats.jarque_bera(r)
    return pd.Series(
        {
            "observations": len(r),
            "mean_daily": r.mean(),
            "std_daily": r.std(),
            "annualised_return": r.mean() * periods,
            "annualised_volatility": r.std() * np.sqrt(periods),
            "skewness": stats.skew(r),
            "excess_kurtosis": stats.kurtosis(r),
            "min": r.min(),
            "max": r.max(),
            "jarque_bera": jb_stat,
            "jarque_bera_p": jb_p,
        }
    )


def residual_diagnostics(returns: pd.Series) -> pd.DataFrame:
    """Combined serial correlation and volatility clustering checks."""
    r = returns.dropna()
    rows = []
    for name, x in {"returns": r, "squared_returns": r**2}.items():
        lb = ljung_box(x)
        for lag, row in lb.iterrows():
            rows.append({"series": name, "test": f"Ljung-Box({lag})", "statistic": row["statistic"], "p_value": row["p_value"]})
    arch = arch_lm_test(r)
    rows.append({"series": "returns", "test": "ARCH-LM(10)", "statistic": arch["statistic"], "p_value": arch["p_value"]})
    return pd.DataFrame(rows)


def stl_decompose(series: pd.Series, period: int = 21, robust: bool = True) -> pd.DataFrame:
    """STL decomposition into trend, seasonal and residual components."""
    res = STL(series.dropna(), period=period, robust=robust).fit()
    return pd.DataFrame({"observed": res.observed, "trend": res.trend, "seasonal": res.seasonal, "resid": res.resid})


def drawdown(close: pd.Series) -> pd.Series:
    """Percentage drawdown from the running maximum."""
    return close / close.cummax() - 1.0
