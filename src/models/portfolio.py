from __future__ import annotations
import pandas as pd

def spread_returns(x: pd.Series, y: pd.Series, beta: float) -> pd.Series:
    return x.pct_change() - beta * y.pct_change()

def apply_positions(spread_ret: pd.Series, signal: pd.Series,
                    slippage_bps: float = 0.0, borrow_bps_daily: float = 0.0) -> pd.Series:
    """
    Execution model:
    - Use previous signal (positions shift by 1)
    - Charge entry/exit slippage when signal changes
    - Borrow cost (daily bps) when short (signal = -1 for 'short spread': short X, long Y)
    """
    pos = signal.shift().fillna(0.0)
    gross_ret = pos * spread_ret

    # Slippage: charge when |Δpos| > 0
    changes = pos.diff().abs().fillna(0.0)
    slip = changes * (slippage_bps / 1e4)

    # Borrow: only when short spread (pos = -1)
    borrow = (pos < 0).astype(float) * (borrow_bps_daily / 1e4)

    net = gross_ret - slip - borrow
    return net.fillna(0.0)
