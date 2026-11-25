"""Train the deployed autoencoder and write artifacts/ae: model, threshold, replay sample and metrics.

Training settings and the threshold rule come from experiments_ae.tune (validation split only). The test split
is used once here, to report the numbers that go in meta.json.
"""
from __future__ import annotations

import argparse
import json

import numpy as np

from bcfl_ae.data import load_ae_clients
from bcfl_ae.detect import DetectParams
from bcfl_ae.federated import ae_config, run_ae_simulation
from bcfl_ids.config import BENIGN, CLASSES, DEVICE_IDS, NUM_CLASSES, PROCESSED_DIR
from bcfl_ids.data import feature_names

from .common import AE_DIR


def replay_sample(per_class: int, seed: int) -> dict:
    """Contiguous stretches of each test stream, so time order (and smoothing) is preserved in replay."""
    rng = np.random.default_rng(seed)
    arrays = {"devices": np.array(DEVICE_IDS)}
    for device in DEVICE_IDS:
        d = PROCESSED_DIR / f"device_{device}"
        x, y = np.load(d / "X_test.npy", mmap_mode="r"), np.asarray(np.load(d / "y_test.npy", mmap_mode="r"))
        for cls in range(NUM_CLASSES):
            idx = np.flatnonzero(y == cls)
            if len(idx) == 0:
                continue
            n = min(per_class, len(idx))
            start = int(rng.integers(0, len(idx) - n + 1))
            arrays[f"x_{device}_{cls}"] = np.asarray(x[idx[start : start + n]], dtype=np.float32)
    return arrays


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--frac", type=float, default=0.30)
    p.add_argument("--rounds", type=int, default=20)
    p.add_argument("--cos-min", type=float, default=-0.2)
    p.add_argument("--ratio-max", type=float, default=3.0)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--epochs", type=int, default=1)
    p.add_argument("--q", type=float, default=0.99)
    p.add_argument("--window", type=int, default=80)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--replay-per-class", type=int, default=3000)
    args = p.parse_args()

    AE_DIR.mkdir(parents=True, exist_ok=True)
    clients = load_ae_clients(args.frac)
    params = DetectParams(q=args.q, window=args.window)
    r = run_ae_simulation(clients, ae_config(defence="proposed", rounds=args.rounds, seed=args.seed, lr=args.lr, local_epochs=args.epochs, cos_min=args.cos_min, ratio_max=args.ratio_max), params, eval_split="test")
    f = r["final"]
    print("threshold", r["threshold"], "auc", f["auc"], {k: round(f["smoothed"][k], 4) for k in ("detection_rate", "false_positive_rate", "mcc")}, flush=True)

    scale = r["scale"]
    np.savez_compressed(AE_DIR / "model.npz", weights=r["weights"].numpy(), mean=scale.mean, std=scale.std, threshold=np.float64(r["threshold"]), window=np.int64(args.window))
    (AE_DIR / "features.json").write_text(json.dumps(feature_names(PROCESSED_DIR)))
    np.savez_compressed(AE_DIR / "replay.npz", **replay_sample(args.replay_per_class, 2026))
    meta = {
        "description": "Benign-only federated autoencoder trained with the proposed defence and no attacker.",
        "train_fraction": args.frac, "rounds": args.rounds, "seed": args.seed, "lr": args.lr, "local_epochs": args.epochs,
        "params": params.__dict__, "threshold": r["threshold"],
        "test": {"auc": f["auc"], "raw": {k: v for k, v in f["raw"].items() if k != "devices"}, "smoothed": {k: v for k, v in f["smoothed"].items() if k != "devices"},
                 "devices_smoothed": f["smoothed"]["devices"]},
        "classes": list(CLASSES),
    }
    (AE_DIR / "meta.json").write_text(json.dumps(meta, indent=1, default=float))
    print("wrote", AE_DIR, flush=True)


if __name__ == "__main__":
    main()
