import pandas as pd
import numpy as np
from src.models.cointegration import engle_granger

def test_engle_granger_stationary_spread():
    # Synthetic cointegrated series: X = Y + noise
    np.random.seed(0)
    y = np.cumsum(np.random.normal(0,1,1000)) + 100
    x = y + np.random.normal(0,0.5,1000)
    idx = pd.date_range("2020-01-01", periods=1000, freq="B")
    res = engle_granger(pd.Series(x, idx), pd.Series(y, idx))
    assert res["coint_pvalue"] < 0.05
