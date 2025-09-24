from __future__ import annotations
import pandas as pd
from itertools import product
from src.models.backtest import backtest_pair

def time_split(idx: pd.DatetimeIndex, train_years: int, test_months: int):
    start, end = idx.min(), idx.max()
    split_train_end = start + pd.DateOffset(years=train_years)
    split_test_end = split_train_end + pd.DateOffset(months=test_months)
    train_mask = (idx >= start) & (idx < split_train_end)
    test_mask  = (idx >= split_train_end) & (idx < split_test_end)
    return train_mask, test_mask

def grid_optimize(prices: pd.DataFrame, x: str, y: str,
                  z_win: int, theta_in_grid: list[float], theta_out_grid: list[float],
                  cost: dict, train_years: int, test_months: int, metric: str = "sharpe"):
    idx = prices.index
    train_mask, test_mask = time_split(idx, train_years, test_months)
    train_prices = prices.loc[train_mask]
    test_prices  = prices.loc[test_mask]

    best, best_score = None, -1e18
    for ti in theta_in_grid:
        for to in theta_out_grid:
            res = backtest_pair(train_prices, x, y, z_win, ti, to, cost["slippage_bps"], cost["borrow_bps_daily"])
            score = res.summary["sharpe_ann"] if metric == "sharpe" else res.summary["final_cum_return"]
            if score > best_score:
                best_score = score
                best = (ti, to)

    ti, to = best
    oos = backtest_pair(test_prices, x, y, z_win, ti, to, cost["slippage_bps"], cost["borrow_bps_daily"])
    return {"best_params": {"theta_in": ti, "theta_out": to, "z_win": z_win},
            "train_score": best_score,
            "test_summary": oos.summary}
