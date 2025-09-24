from __future__ import annotations
import numpy as np
import pandas as pd

def rolling_zscore(series: pd.Series, window: int) -> pd.Series:
    mu = series.rolling(window).mean()
    sigma = series.rolling(window).std(ddof=0)
    z = (series - mu) / sigma
    return z.dropna()

def hedge_ratio_ols(x: pd.Series, y: pd.Series) -> float:
    # β minimizing (x - βy)^2
    beta = np.sum(y * x) / np.sum(y * y)
    return float(beta)
