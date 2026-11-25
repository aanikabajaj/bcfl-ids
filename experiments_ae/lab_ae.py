"""Train the federated autoencoder on lab traffic (benign rows only) and evaluate it in time order.

    python -m experiments_ae.lab_ae tune     # settings chosen on the validation split only
    python -m experiments_ae.lab_ae build    # train with the chosen settings, test + stealth + overfitting checks, write artifacts/ae_lab
"""
from __future__ import annotations

import argparse
import itertools
import json
import time

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

from bcfl_ae.data import load_ae_clients
from bcfl_ae.detect import DetectParams, agree_threshold, client_error_stats
from bcfl_ae.federated import ae_config, run_ae_simulation
from bcfl_ae.model import Autoencoder, row_errors
from bcfl_ids.config import ARTIFACTS_DIR, BENIGN, DEVICE_IDS
from bcfl_ids.model import load_flat
from live.extractor import NAMES

from .lab_eval import LAB_DIR, evaluate_lab, load_split

OUT = ARTIFACTS_DIR / "results_lab"
AE_LAB = ARTIFACTS_DIR / "ae_lab"
TRIM = 3


def model_from(weights) -> Autoencoder:
    m = Autoencoder()
    load_flat(m, weights)
    m.eval()
    return m


def train(clients, frac_unused, epochs: int, lr: float, rounds: int, seed: int, cos_min: float = -0.2, ratio_max: float = 3.0, q: float = 0.99, window: int = 80):
    cfg = ae_config(defence="proposed", rounds=rounds, seed=seed, lr=lr, local_epochs=epochs, cos_min=cos_min, ratio_max=ratio_max)
    return run_ae_simulation(clients, cfg, DetectParams(q=q, window=window), eval_split=None)


def threshold_for(model, scale, clients, q: float) -> float:
    stats = [client_error_stats(model, scale, c.x_val_benign) for c in clients]
    return agree_threshold(stats, DetectParams(q=q), TRIM)


def device_thresholds(model, scale, clients, q: float) -> dict:
    """Each device's own benign-validation error quantile: calibrated locally, nothing shared."""
    return {c.device: float(np.quantile(row_errors(model, scale.apply(c.x_val_benign)), q)) for c in clients}


def tune(args) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for frac, epochs in itertools.product(args.fracs, args.epochs):
        clients = load_ae_clients(frac, base=LAB_DIR)
        t0 = time.time()
        r = train(clients, frac, epochs, args.lr, args.rounds, seed=101)
        model, scale = model_from(r["weights"]), r["scale"]
        for q in args.qs:
            for mode in ("global", "device"):
                thr = threshold_for(model, scale, clients, q) if mode == "global" else device_thresholds(model, scale, clients, q)
                for w in args.windows:
                    ev = evaluate_lab(model, scale, thr, w, "val")
                    s = ev["smoothed"]
                    row = {"frac": frac, "epochs": epochs, "q": q, "mode": mode, "window": w, "auc": ev["auc"], "detection": s["detection_rate"],
                           "fpr": s["false_positive_rate"], "mcc": s["mcc"], "false_alerts_per_hour": ev["false_alerts_per_hour_per_device"],
                           "score": s["detection_rate"] - 5 * s["false_positive_rate"], "seconds": round(time.time() - t0, 1)}
                    rows.append(row)
                    print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()}, flush=True)
    best = max(rows, key=lambda r: r["score"])
    (OUT / "tuning_lab.json").write_text(json.dumps({"selection": "validation split only; score = detection - 5 x false-positive rate", "best": best, "rows": rows}, indent=1))
    print("best", best)


def build(args) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    AE_LAB.mkdir(parents=True, exist_ok=True)
    clients = load_ae_clients(args.frac, base=LAB_DIR)
    r = train(clients, args.frac, args.epochs, args.lr, args.rounds, seed=1, q=args.q, window=args.window)
    model, scale, thr = model_from(r["weights"]), r["scale"], r["threshold"]
    result = {"settings": vars(args), "threshold": thr}
    result["test"] = evaluate_lab(model, scale, thr, args.window, "test", vote_seconds=args.vote_seconds, min_rows=args.min_rows)
    result["stealth"] = evaluate_lab(model, scale, thr, args.window, "stealth", vote_seconds=args.vote_seconds, min_rows=args.min_rows)
    result["val"] = evaluate_lab(model, scale, thr, args.window, "val", vote_seconds=args.vote_seconds, min_rows=args.min_rows)
    print("test", {k: round(v, 4) for k, v in result["test"]["smoothed"].items() if isinstance(v, float)}, "auc", result["test"]["auc"], flush=True)
    print("stealth", {k: round(v, 4) for k, v in result["stealth"]["smoothed"].items() if isinstance(v, float)}, flush=True)
    print("per family (test, smoothed)", {k: round(v, 3) for k, v in result["test"]["smoothed"]["per_family_detection"].items()}, flush=True)
    print("per device (test, smoothed)", {k: {a: (round(b, 3) if b is not None else None) for a, b in v.items()} for k, v in result["test"]["per_device"].items()}, flush=True)
    print("delays", result["test"]["delay_summary"], flush=True)

    np.savez_compressed(AE_LAB / "model.npz", weights=r["weights"].numpy(), mean=scale.mean, std=scale.std, threshold=np.float64(thr), window=np.int64(args.window))
    (AE_LAB / "features.json").write_text(json.dumps(NAMES))
    (AE_LAB / "meta.json").write_text(json.dumps({"description": "Benign-only federated autoencoder trained on virtual-lab traffic (live.lab), proposed defence, no attacker.",
                                                  "train_fraction": args.frac, "rounds": args.rounds, "lr": args.lr, "local_epochs": args.epochs, "params": {"q": args.q, "window": args.window, "vote_seconds": args.vote_seconds, "min_rows": args.min_rows},
                                                  "threshold": thr, "test": {"auc": result["test"]["auc"], "smoothed": {k: v for k, v in result["test"]["smoothed"].items() if k != "per_family_detection"}}}, indent=1, default=float))
    (OUT / "ae_lab.json").write_text(json.dumps(result, indent=1, default=float))
    print("wrote", AE_LAB, flush=True)
    if args.skip_checks:
        return

    # overfitting checks: the same ones as on the dataset ------------------------------------------------------
    err = {"train": [], "val": [], "test": []}
    for c in clients:
        err["train"].append(row_errors(model, scale.apply(c.x_train)).mean())
        err["val"].append(row_errors(model, scale.apply(c.x_val_benign)).mean())
        x, y, _ = load_split(c.device, "test")
        idx = np.flatnonzero(y == BENIGN)
        err["test"].append(row_errors(model, scale.apply(np.asarray(x[idx]))).mean() if len(idx) else float("nan"))
    result["mean_benign_error"] = {k: float(np.nanmean(v)) for k, v in err.items()}
    tb = np.concatenate([row_errors(model, scale.apply(c.x_train)) for c in clients])
    ta = np.concatenate([row_errors(model, scale.apply(c.x_attack)) for c in clients])
    result["auc_train"] = float(roc_auc_score(np.r_[np.zeros(len(tb)), np.ones(len(ta))], np.r_[tb, ta]))
    poisoned = [type(c)(c.device, c.x_attack, c.x_attack, c.y_attack, c.x_val_benign, c.base) for c in clients]
    rc = train(poisoned, args.frac, args.epochs, args.lr, args.rounds, seed=1, q=args.q, window=args.window)
    mc = model_from(rc["weights"])
    result["control_trained_on_attacks_only_auc"] = evaluate_lab(mc, rc["scale"], rc["threshold"], args.window, "val", vote_seconds=args.vote_seconds, min_rows=args.min_rows)["auc"]
    print("gap", result["mean_benign_error"], "auc train/val/test", result["auc_train"], result["val"]["auc"], result["test"]["auc"], "control", result["control_trained_on_attacks_only_auc"], flush=True)

    lodo = {}
    for held in DEVICE_IDS:
        r8 = train([c for c in clients if c.device != held], args.frac, args.epochs, args.lr, args.rounds, seed=1, q=args.q, window=args.window)
        ev = evaluate_lab(model_from(r8["weights"]), r8["scale"], r8["threshold"], args.window, "test", devices=[held], vote_seconds=args.vote_seconds, min_rows=args.min_rows)
        lodo[str(held)] = {"auc": ev["auc"], "detection_rate": ev["smoothed"]["detection_rate"], "false_positive_rate": ev["smoothed"]["false_positive_rate"]}
        print("held out", held, lodo[str(held)], flush=True)
    result["leave_one_device_out"] = lodo
    (OUT / "ae_lab.json").write_text(json.dumps(result, indent=1, default=float))
    print("checks written", OUT / "ae_lab.json")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=("tune", "build"))
    p.add_argument("--fracs", type=float, nargs="*", default=[0.05, 0.15])
    p.add_argument("--epochs", type=int, nargs="*", default=[1, 2])
    p.add_argument("--qs", type=float, nargs="*", default=[0.99, 0.995])
    p.add_argument("--windows", type=int, nargs="*", default=[40, 80])
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--rounds", type=int, default=20)
    p.add_argument("--frac", type=float, default=0.10)
    p.add_argument("--q", type=float, default=0.99)
    p.add_argument("--window", type=int, default=80)
    p.add_argument("--vote-seconds", type=float, default=2.0)
    p.add_argument("--min-rows", type=int, default=20)
    p.add_argument("--skip-checks", action="store_true", help="build: write the model and test numbers, skip the slow overfitting checks")
    a = p.parse_args()
    if a.mode == "tune":
        tune(a)
    else:
        a.epochs = a.epochs[0] if isinstance(a.epochs, list) else a.epochs
        build(a)


if __name__ == "__main__":
    main()

