from __future__ import annotations

import pandas as pd


def zscore_signals(
    z: pd.Series,
    theta_in: float,
    theta_out: float,
    entry_gate: pd.Series | None = None,
) -> pd.Series:
    """Create stateful z-score signals, optionally gating new entries."""
    state = 0
    sig = []
    gate = entry_gate.reindex(z.index).fillna(False) if entry_gate is not None else None

    for timestamp, val in z.items():
        if state == 0:
            allowed = True if gate is None else bool(gate.loc[timestamp])
            if allowed and val > theta_in:
                state = -1
            elif allowed and val < -theta_in:
                state = 1
        elif abs(val) < theta_out:
            state = 0
        sig.append(state)

    return pd.Series(sig, index=z.index, name="signal")
