"""Shared helpers for the autoencoder experiments. Results go to artifacts/results_ae/."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from bcfl_ids.config import ARTIFACTS_DIR

RESULTS_AE = ARTIFACTS_DIR / "results_ae"
AE_DIR = ARTIFACTS_DIR / "ae"


def _plain(o):
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if hasattr(o, "item"):
        return o.item()
    raise TypeError(type(o))


def save_json(name: str, payload) -> Path:
    RESULTS_AE.mkdir(parents=True, exist_ok=True)
    path = RESULTS_AE / name
    path.write_text(json.dumps(payload, indent=1, default=_plain))
    return path


def compact(result: dict) -> dict:
    """One run as stored: no weights, no per-round client records."""
    return {
        "config": result["config"], "params": result["params"], "final": result["final"], "threshold": result["threshold"],
        "val_error_curve": [h["val_error"] for h in result["history"]],
        "false_reject_rate": result["false_reject_rate"], "attacker_reject_rate": result["attacker_reject_rate"],
        "reputation": result["reputation"], "elapsed_s": result["elapsed_s"],
    }
