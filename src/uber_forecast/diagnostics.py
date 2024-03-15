from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.diagnostic import acorr_ljungbox, het_arch
from statsmodels.tsa.seasonal import STL
from statsmodels.tsa.stattools import adfuller, kpss


def adf_test(series: pd.Series) -> dict:
    stat, pvalue, lags, nobs, crit, _ = adfuller(series.dropna(), autolag="AIC")
    return {"test": "ADF", "statistic": stat, "p_value": pvalue, "lags": lags, "crit_5pct": crit["5%"]}


def kpss_test(series: pd.Series) -> dict:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        stat, pvalue, lags, crit = kpss(series.dropna(), regression="c", nlags="auto")
    return {"test": "KPSS", "statistic": stat, "p_value": pvalue, "lags": lags, "crit_5pct": crit["5%"]}
