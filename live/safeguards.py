"""The safeguards for live federated rounds (docs/GATE_FIX.md), applied by default wherever the live system federates.

Unguarded rounds on unchanged traffic destroyed detection (the 24-hour soak, docs/RESULTS_LAB.md). The safeguards: train each update on at most
UPDATE_ROWS rows, test it on trusted normal rows of its own device, reject updates whose first layer looks like random noise, and run a round only
when the running model already flags at least DRIFT_MIN of the held-back normal rows.
"""
from __future__ import annotations

import numpy as np

UPDATE_ROWS = 1500
ANCHOR_ROWS = 300
RANK_MIN = 0.3
DRIFT_MIN = 0.05


def trusted_rows(devices, seed: int, rows: int = ANCHOR_ROWS) -> dict[int, np.ndarray]:
    """Up to `rows` normal validation rows per device from the lab recording: the coordinator's trusted data. Not from any test window."""
    from experiments_ae.lab_eval import load_split

    rng = np.random.default_rng(seed + 99)
    out = {}
    for d in devices:
        x, y, _ = load_split(d, "val")
        normal = np.flatnonzero(np.asarray(y) == 0)
        out[d] = np.asarray(x[np.sort(rng.choice(normal, size=min(rows, len(normal)), replace=False))])
    return out


def apply_safeguards(coord, agents: dict, fed, seed: int = 0, force_rounds: bool = False) -> None:
    """Set the safeguards on a coordinator, its agents and the round scheduler. `force_rounds` leaves the drift gate out, so that rounds run (and the
    update checks can be watched) although normal traffic has not changed; accepted rounds then cost detection (docs/GATE_FIX.md)."""
    for agent in agents.values():
        agent.max_update_rows = UPDATE_ROWS
    own = trusted_rows(sorted(agents), seed)
    coord.set_anchor(np.concatenate(list(own.values())), by_device=own)
    coord.rank_min = RANK_MIN
    coord.anchor_primary = True
    fed.drift_min = None if force_rounds else DRIFT_MIN
