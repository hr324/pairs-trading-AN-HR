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


def pair_ml_dataset(
    prices: pd.DataFrame,
    x_tk: str,
    y_tk: str,
    beta: float,
    zscore_window: int,
    feature_window: int,
    horizon: int,
    entry_threshold: float,
    exit_band: float,
) -> tuple[pd.DataFrame, pd.Series]:
    """Build past-only pair features and a future mean-reversion target."""
    pair = prices[[x_tk, y_tk]].dropna()
    x, y = pair[x_tk], pair[y_tk]
    spread = x - beta * y

    mu = spread.rolling(zscore_window).mean()
    sigma = spread.rolling(zscore_window).std(ddof=0)
    z = (spread - mu) / sigma.replace(0.0, np.nan)

    x_ret = x.pct_change()
    y_ret = y.pct_change()
    spread_step = spread.diff()
    spread_scale = spread_step.rolling(feature_window).std(ddof=0)

    X = pd.DataFrame(
        {
            "zscore": z,
            "abs_zscore": z.abs(),
            "z_delta_1": z.diff(),
            "z_delta_5": z.diff(5),
            "spread_step_scaled": spread_step / spread_scale.replace(0.0, np.nan),
            "spread_vol": spread_scale,
            "return_corr": x_ret.rolling(feature_window).corr(y_ret),
            "x_vol": x_ret.rolling(feature_window).std(ddof=0),
            "y_vol": y_ret.rolling(feature_window).std(ddof=0),
        }
    )

    future_abs_z = pd.concat(
        [z.shift(-step).abs() for step in range(1, horizon + 1)], axis=1
    ).min(axis=1)
    target = (future_abs_z <= exit_band).astype(float)
    target[future_abs_z.isna()] = np.nan

    data = X.join(target.rename("target")).dropna()
    data = data[data["abs_zscore"] >= entry_threshold]
    return data.drop(columns="target"), data["target"].astype(int)
