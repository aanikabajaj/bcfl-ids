"""Choose training settings, threshold rule and smoothing window on the VALIDATION split and calibration seeds only.

The test split is never read here. Detection is measured on validation attack rows, which is a disclosed
use of attack data for choosing two scalars (quantile, window); the autoencoder itself never sees attacks.
"""
from __future__ import annotations

import argparse
import itertools

import numpy as np

from bcfl_ae.data import load_ae_clients
from bcfl_ae.detect import DetectParams, QUANTILES, agree_threshold, client_error_stats, evaluate
from bcfl_ae.federated import ae_config, run_ae_simulation
from bcfl_ids.model import load_flat

from .common import save_json

CALIBRATION_SEEDS = (101, 102)
SETTINGS = [(1e-3, 1), (3e-3, 1), (1e-3, 3), (3e-3, 3), (3e-3, 5)]  # (learning rate, local epochs)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--frac", type=float, default=0.10)
    p.add_argument("--rounds", type=int, default=20)
    p.add_argument("--eval-frac", type=float, default=0.25)
    args = p.parse_args()
    clients = load_ae_clients(args.frac)
    out = {"frac": args.frac, "rounds": args.rounds, "settings": []}

    for lr, epochs in SETTINGS:
        rows = []
        for seed in CALIBRATION_SEEDS:
            r = run_ae_simulation(clients, ae_config(defence="proposed", rounds=args.rounds, seed=seed, lr=lr, local_epochs=epochs), DetectParams(window=20), eval_split="val", eval_frac=args.eval_frac)
            rows.append({"seed": seed, "auc": r["final"]["auc"], "val_error": r["history"][-1]["val_error"], "elapsed": r["elapsed_s"],
                         **{k: r["final"]["smoothed"][k] for k in ("detection_rate", "false_positive_rate", "mcc", "worst_device_fpr")}})
        out["settings"].append({"lr": lr, "local_epochs": epochs, "runs": rows, "auc_mean": float(np.mean([x["auc"] for x in rows])), "mcc_mean": float(np.mean([x["mcc"] for x in rows]))})
        print(lr, epochs, {k: round(float(np.mean([x[k] for x in rows])), 4) for k in ("auc", "detection_rate", "false_positive_rate", "mcc", "val_error")}, flush=True)
    save_json("tuning.json", out)

    best = max(out["settings"], key=lambda s: (s["mcc_mean"], s["auc_mean"]))
    print("best", best["lr"], best["local_epochs"], flush=True)
    sweep = []
    for seed in CALIBRATION_SEEDS:
        r = run_ae_simulation(clients, ae_config(defence="proposed", rounds=args.rounds, seed=seed, lr=best["lr"], local_epochs=best["local_epochs"]), eval_split=None)
        from bcfl_ae.model import Autoencoder
        m = Autoencoder(); load_flat(m, r["weights"]); m.eval()
        stats = client_error_stats  # noqa: F841
        for q, win in itertools.product(QUANTILES, (1, 5, 10, 20, 40, 80)):
            prm = DetectParams(q=q, window=win)
            thr = agree_threshold(r["error_stats"], prm, 3)
            f = evaluate(m, r["scale"], thr, clients, prm, "val", args.eval_frac, auc=False)["smoothed"]
            sweep.append({"seed": seed, "q": q, "window": win, **{k: f[k] for k in ("detection_rate", "false_positive_rate", "mcc", "worst_device_fpr")}})
            print(seed, q, win, {k: round(f[k], 4) for k in ("detection_rate", "false_positive_rate", "mcc", "worst_device_fpr")}, flush=True)
    out["threshold_sweep"] = sweep
    out["best_training"] = {"lr": best["lr"], "local_epochs": best["local_epochs"]}
    save_json("tuning.json", out)


if __name__ == "__main__":
    main()
