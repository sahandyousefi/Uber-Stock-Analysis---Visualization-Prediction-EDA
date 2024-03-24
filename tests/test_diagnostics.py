import numpy as np
import pandas as pd

from uber_forecast import diagnostics as diag


def _white_noise(n=800, seed=0):
    return pd.Series(np.random.default_rng(seed).normal(0, 0.02, n))
