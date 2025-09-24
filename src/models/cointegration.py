from __future__ import annotations
import pandas as pd
from statsmodels.tsa.stattools import coint, adfuller
from src.features.transforms import hedge_ratio_ols

def engle_granger(x: pd.Series, y: pd.Series) -> dict:
    # 1) β via OLS
    beta = hedge_ratio_ols(x, y)
    spread = x - beta * y
    spread = spread.dropna()

    # 2) ADF on residuals
    adf_stat, adf_p, _, _, _, _ = adfuller(spread.dropna(), autolag='AIC')

    # 3) statsmodels coint
    score, coint_p, _ = coint(x, y)

    return {
        "beta": beta,
        "spread": spread,
        "adf_pvalue": float(adf_p),
        "coint_pvalue": float(coint_p)
    }
