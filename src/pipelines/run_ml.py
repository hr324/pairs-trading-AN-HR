from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, brier_score_loss, roc_auc_score

from src.ai.nets.pairnet import PairNet
from src.data.data_loader import load_prices
from src.features.transforms import hedge_ratio_ols, pair_ml_dataset, rolling_zscore
from src.models.portfolio import apply_positions, spread_returns
from src.models.signals import zscore_signals
from src.utils.config import load_config
from src.utils.logging_conf import setup_logging


def main():
    setup_logging()
    cfg = load_config()
    ml = cfg["ml"]

    prices = load_prices(
        cfg["data"]["tickers"],
        cfg["data"]["start"],
        cfg["data"]["end"],
        cache_path="data/raw/prices.parquet",
    )
    pairs = pd.read_csv("data/interim/selected_pairs.csv").head(ml["max_pairs"])

    rows = []
    for _, row in pairs.iterrows():
        x_tk, y_tk = row["x"], row["y"]
        pair_prices = prices[[x_tk, y_tk]].dropna()
        split_pos = int(len(pair_prices) * ml["train_fraction"])
        if split_pos <= max(cfg["features"]["zscore_window"], ml["feature_window"]):
            continue

        split_date = pair_prices.index[split_pos]
        train_prices = pair_prices.iloc[:split_pos]
        beta = hedge_ratio_ols(train_prices[x_tk], train_prices[y_tk])

        X, y = pair_ml_dataset(
            pair_prices,
            x_tk,
            y_tk,
            beta=beta,
            zscore_window=cfg["features"]["zscore_window"],
            feature_window=ml["feature_window"],
            horizon=ml["horizon_days"],
            entry_threshold=ml["entry_threshold"],
            exit_band=ml["exit_band"],
        )

        embargo_date = split_date - pd.offsets.BDay(ml["horizon_days"])
        train_mask = X.index < embargo_date
        test_mask = X.index >= split_date
        X_train, y_train = X.loc[train_mask], y.loc[train_mask]
        X_test, y_test = X.loc[test_mask], y.loc[test_mask]

        if len(X_train) < ml["min_train_samples"] or len(X_test) == 0:
            continue
        if y_train.nunique() < 2:
            continue

        model = PairNet(
            hidden_layer_sizes=tuple(ml["hidden_layers"]),
            max_iter=ml["max_iter"],
            random_state=ml["random_state"],
        ).fit(X_train, y_train)
        proba = model.predict_proba(X_test)
        pred = (proba >= ml["probability_threshold"]).astype(int)

        auc = np.nan
        if y_test.nunique() == 2:
            auc = roc_auc_score(y_test, proba)

        spread = pair_prices[x_tk] - beta * pair_prices[y_tk]
        z = rolling_zscore(spread, cfg["features"]["zscore_window"])
        z_test = z[z.index >= split_date]
        gate = pd.Series(proba >= ml["probability_threshold"], index=X_test.index)
        gate = gate.reindex(z_test.index).fillna(False)

        baseline_signal = zscore_signals(
            z_test, cfg["trade"]["theta_in"], cfg["trade"]["theta_out"]
        )
        ml_signal = zscore_signals(
            z_test, cfg["trade"]["theta_in"], cfg["trade"]["theta_out"], gate
        )
        pair_ret = spread_returns(
            pair_prices[x_tk], pair_prices[y_tk], beta
        ).reindex(z_test.index)
        baseline_pnl = apply_positions(
            pair_ret,
            baseline_signal,
            cfg["trade"]["slippage_bps"],
            cfg["trade"]["borrow_bps_daily"],
        )
        ml_pnl = apply_positions(
            pair_ret,
            ml_signal,
            cfg["trade"]["slippage_bps"],
            cfg["trade"]["borrow_bps_daily"],
        )

        def sharpe(pnl):
            return float((pnl.mean() / (pnl.std(ddof=0) + 1e-12)) * np.sqrt(252))

        rows.append(
            {
                "x": x_tk,
                "y": y_tk,
                "train_samples": len(X_train),
                "test_samples": len(X_test),
                "positive_rate_test": float(y_test.mean()),
                "accuracy": float(accuracy_score(y_test, pred)),
                "roc_auc": float(auc),
                "brier": float(brier_score_loss(y_test, proba)),
                "baseline_return": float((1.0 + baseline_pnl).prod() - 1.0),
                "ml_gated_return": float((1.0 + ml_pnl).prod() - 1.0),
                "baseline_sharpe": sharpe(baseline_pnl),
                "ml_gated_sharpe": sharpe(ml_pnl),
                "baseline_trades": int((baseline_signal.diff().abs() > 0).sum()),
                "ml_gated_trades": int((ml_signal.diff().abs() > 0).sum()),
            }
        )

    out = pd.DataFrame(rows)
    Path("data/results").mkdir(parents=True, exist_ok=True)
    out.to_csv("data/results/pairnet_summary.csv", index=False)
    print(out.sort_values("roc_auc", ascending=False, na_position="last"))


if __name__ == "__main__":
    main()
