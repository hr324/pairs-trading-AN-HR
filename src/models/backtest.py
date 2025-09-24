from __future__ import annotations
import pandas as pd
from dataclasses import dataclass
from src.features.transforms import rolling_zscore, hedge_ratio_ols
from src.models.signals import zscore_signals
from src.models.portfolio import spread_returns, apply_positions

@dataclass
class BacktestResult:
    daily: pd.Series
    cum: pd.Series
    summary: dict

def backtest_pair(prices: pd.DataFrame, x_tk: str, y_tk: str,
                  z_win: int, theta_in: float, theta_out: float,
                  slippage_bps: float, borrow_bps_daily: float) -> BacktestResult:
    x, y = prices[x_tk].dropna(), prices[y_tk].dropna()
    idx = x.index.intersection(y.index)
    x, y = x.loc[idx], y.loc[idx]

    # Fixed hedge ratio
    beta = hedge_ratio_ols(x, y)
    spread = x - beta * y
    z = rolling_zscore(spread, z_win)
    # align
    x, y = x.loc[z.index], y.loc[z.index]

    signal = zscore_signals(z, theta_in, theta_out)
    ret = spread_returns(x, y, beta).loc[z.index]
    pnl = apply_positions(ret, signal, slippage_bps, borrow_bps_daily)

    cum = (1.0 + pnl).cumprod()
    summary = {
        "final_cum_return": float(cum.iloc[-1] - 1.0),
        "daily_mean": float(pnl.mean()),
        "daily_std": float(pnl.std(ddof=0)),
        "sharpe_ann": float((pnl.mean() / (pnl.std(ddof=0) + 1e-12)) * (252 ** 0.5)),
        "trades": int((signal.diff().abs() > 0).sum())
    }
    return BacktestResult(daily=pnl, cum=cum, summary=summary)
