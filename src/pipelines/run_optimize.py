from __future__ import annotations
import pandas as pd
from src.utils.config import load_config
from src.utils.logging_conf import setup_logging
from src.data.data_loader import load_prices
from src.models.optimize import grid_optimize

def main():
    setup_logging()
    cfg = load_config()
    prices = load_prices(cfg["data"]["tickers"], cfg["data"]["start"], cfg["data"]["end"], cache_path="data/raw/prices.parquet")
    pairs = pd.read_csv("data/interim/selected_pairs.csv").head(10)  # keep it small

    z_win = cfg["features"]["zscore_window"]
    thetas_in = cfg["optimize"]["theta_in_grid"]
    thetas_out = cfg["optimize"]["theta_out_grid"]
    cost = {"slippage_bps": cfg["trade"]["slippage_bps"], "borrow_bps_daily": cfg["trade"]["borrow_bps_daily"]}
    train_years = cfg["optimize"]["train_years"]
    test_months = cfg["optimize"]["test_months"]
    metric = cfg["optimize"]["metric"]

    rows = []
    for _, r in pairs.iterrows():
        x, y = r["x"], r["y"]
        res = grid_optimize(prices[[x, y]].dropna(), x, y, z_win, thetas_in, thetas_out, cost, train_years, test_months, metric)
        rows.append({"x": x, "y": y, **res["best_params"], "train_score": res["train_score"], **res["test_summary"]})

    out = pd.DataFrame(rows)
    out.to_csv("data/results/optimize_summary.csv", index=False)
    print(out.sort_values("final_cum_return", ascending=False).head(10))

if __name__ == "__main__":
    main()
