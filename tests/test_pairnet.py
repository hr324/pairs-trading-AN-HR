import numpy as np
import pandas as pd

from src.ai.nets.pairnet import PairNet
from src.features.transforms import hedge_ratio_ols, pair_ml_dataset


def test_pair_ml_dataset_and_pairnet():
    rng = np.random.default_rng(7)
    n = 900
    idx = pd.date_range("2020-01-01", periods=n, freq="B")
    y = 100 + np.cumsum(rng.normal(0, 0.8, n))
    deviation = np.zeros(n)
    for i in range(1, n):
        deviation[i] = 0.85 * deviation[i - 1] + rng.normal(0, 1.2)
    x = y + deviation
    prices = pd.DataFrame({"X": x, "Y": y}, index=idx)

    beta = hedge_ratio_ols(prices.iloc[:600]["X"], prices.iloc[:600]["Y"])
    X, target = pair_ml_dataset(
        prices,
        "X",
        "Y",
        beta=beta,
        zscore_window=40,
        feature_window=15,
        horizon=5,
        entry_threshold=0.8,
        exit_band=0.5,
    )

    assert not X.empty
    assert set(target.unique()) == {0, 1}

    split = int(len(X) * 0.7)
    model = PairNet(hidden_layer_sizes=(16,), max_iter=150, random_state=1)
    model.fit(X.iloc[:split], target.iloc[:split])
    proba = model.predict_proba(X.iloc[split:])

    assert len(proba) == len(X) - split
    assert np.all((0.0 <= proba) & (proba <= 1.0))


def test_entry_gate_blocks_new_positions():
    from src.models.signals import zscore_signals

    idx = pd.date_range("2024-01-01", periods=5, freq="D")
    z = pd.Series([0.0, 2.5, 2.4, 0.5, -2.5], index=idx)
    gate = pd.Series([False, False, True, True, True], index=idx)
    signal = zscore_signals(z, theta_in=2.0, theta_out=1.0, entry_gate=gate)

    assert signal.tolist() == [0, 0, -1, 0, 1]
