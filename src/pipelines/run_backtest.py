from __future__ import annotations
import pandas as pd
import matplotlib.pyplot as plt
from src.utils.config import load_config
from src.utils.logging_conf import setup_logging
from src.data.data_loader import load_prices
from src.models.backtest import backtest_pair

def main():
    setup_logging()
    cfg = load_config()
    z_win = cfg["features"]["zscore_window"]
    ti, to = cfg["trade"]["theta_in"], cfg["trade"]["theta_out"]
    slp, brw = cfg["trade"]["slippage_bps"], cfg["trade"]["borrow_bps_daily"]

    pairs = pd.read_csv("data/interim/selected_pairs.csv")
    prices = load_prices(cfg["data"]["tickers"], cfg["data"]["start"], cfg["data"]["end"], cache_path="data/raw/prices.parquet")

    results = []
    for _, row in pairs.iterrows():
        x, y = row["x"], row["y"]
        res = backtest_pair(prices, x, y, z_win, ti, to, slp, brw)
        results.append({"x": x, "y": y, **res.summary})
        res.cum.plot(label=f"{x}-{y}")

    if cfg["plot"]["show"]:
        plt.legend()
        plt.title("Cumulative returns (per pair)")
        plt.ylabel("Growth of $1")
        plt.tight_layout()
        plt.savefig("data/results/cum_returns.png", dpi=150)
        plt.show()

    pd.DataFrame(results).to_csv("data/results/summary.csv", index=False)
    print(pd.DataFrame(results).sort_values("final_cum_return", ascending=False).head(10))

if __name__ == "__main__":
    main()
