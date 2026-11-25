"""A model fitted to one device's own normal traffic: own feature scale, own autoencoder, own threshold.

    python -m live.own_model --device 4            # fit on data/lab/device_4 train split -> artifacts/own_models/device_4

Used for devices whose normal traffic is bursty enough that the shared model cannot separate it from attacks (docs/DEVICE4_OWN_MODEL.md).
The threshold is the `q` quantile of the device's own training errors (default 0.999). The saved folder has the same layout as a shared
model (model.npz, meta.json, features.json), so ModelBundle.load reads it and EdgeAgent(own_model=True) scores with it.
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import numpy as np
import torch
from torch import nn

from bcfl_ae.model import Autoencoder, row_errors
from bcfl_ids.config import ARTIFACTS_DIR, BENIGN
from bcfl_ids.scaler import aggregate_pooled, client_stats

OWN_DIR = ARTIFACTS_DIR / "own_models"


def fit_own(x: np.ndarray, epochs: int = 15, seed: int = 0, q: float = 0.9995, max_rows: int = 80_000, window: int = 80, vote_seconds: float = 2.0, min_rows: int = 20):
    """`x`: the device's normal rows (signed-log features). Returns (weights, mean, std, threshold, meta)."""
    rng = np.random.default_rng(seed)
    x = np.asarray(x, dtype=np.float32)
    if len(x) > max_rows:
        x = x[rng.choice(len(x), max_rows, replace=False)]
    scale = aggregate_pooled([client_stats(x)])
    xs = torch.from_numpy(scale.apply(x))
    torch.manual_seed(seed)
    m = Autoencoder()
    opt = torch.optim.Adam(m.parameters(), 1e-3)
    for _ in range(epochs):
        perm = torch.randperm(len(xs))
        for i in range(0, len(xs), 512):
            b = xs[perm[i : i + 512]]
            loss = ((m(b) - b) ** 2).mean()
            opt.zero_grad(); loss.backward(); opt.step()
    m.eval()
    thr = float(np.quantile(row_errors(m, scale.apply(x)), q))
    w = nn.utils.parameters_to_vector(m.parameters()).detach().numpy().astype(np.float32)
    meta = {"description": "Autoencoder fitted to one device's own normal traffic (live/own_model.py).", "params": {"q": q, "window": window, "vote_seconds": vote_seconds, "min_rows": min_rows},
            "train_rows": int(len(x)), "epochs": epochs, "seed": seed}
    return w, scale.mean, scale.std, thr, meta


def save_own(directory: Path, w, mean, std, thr, meta, window: int = 80, features_from: Path = ARTIFACTS_DIR / "ae_lab") -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    np.savez(directory / "model.npz", weights=w, mean=mean, std=std, threshold=np.float64(thr), window=np.int64(window))
    (directory / "meta.json").write_text(json.dumps(meta, indent=1))
    shutil.copy(features_from / "features.json", directory / "features.json")
    return directory


def main() -> None:
    from experiments_ae.lab_eval import load_split
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", type=int, required=True)
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--q", type=float, default=0.9995, help="threshold quantile of the device's own training errors (0.999 gave 15-18 false alerts per 3 h live, 0.9995 gave 4-7)")
    ap.add_argument("--out", default="", help="output folder (default artifacts/own_models/device_<n>)")
    a = ap.parse_args()
    x, y, _ = load_split(a.device, "train")
    x = np.asarray(x)[np.asarray(y) == BENIGN]
    w, mean, std, thr, meta = fit_own(x, a.epochs, a.seed, a.q)
    print("saved", save_own(Path(a.out) if a.out else OWN_DIR / f"device_{a.device}", w, mean, std, thr, meta), "threshold", thr, "rows", meta["train_rows"])


if __name__ == "__main__":
    main()
