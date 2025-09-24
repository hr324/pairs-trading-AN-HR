from __future__ import annotations
import pandas as pd

def zscore_signals(z: pd.Series, theta_in: float, theta_out: float) -> pd.Series:
    """
    +1: long spread (long X, short Y)
    -1: short spread (short X, long Y)
     0: flat
    """
    state = 0
    sig = []

    for val in z:
        if state == 0:
            if val > theta_in:
                state = -1
            elif val < -theta_in:
                state = 1
        else:
            if abs(val) < theta_out:
                state = 0
        sig.append(state)

    return pd.Series(sig, index=z.index, name="signal")
