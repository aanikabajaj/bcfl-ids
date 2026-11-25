"""Overfitting and leakage checks for the autoencoder, with the tuned settings.

 1. gap: reconstruction error and AUC on train / validation / test
 2. control: an autoencoder trained on ATTACK rows only must NOT detect attacks (AUC should invert)
 3. exact-duplicate leakage: how many test vectors also occur in the training split, per class
 4. leave-one-device-out: train on 8 devices, test on the 9th, which the model never saw
 5. dedup-aware detection: headline numbers with and without the frozen-vector families
"""
from __future__ import annotations

import argparse

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

from bcfl_ae.data import load_ae_clients
from bcfl_ae.detect import DetectParams, evaluate
from bcfl_ae.federated import ae_config, local_train, run_ae_simulation
from bcfl_ae.model import Autoencoder, initial_weights, row_errors
from bcfl_ids.config import BENIGN, CLASSES, DEVICE_IDS, PROCESSED_DIR
from bcfl_ids.model import load_flat
from bcfl_ids.scaler import Scale

from .common import save_json


def model_from(r) -> Autoencoder:
    m = Autoencoder()
    load_flat(m, r["weights"])
    m.eval()
    return m


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--frac", type=float, default=0.10)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--q", type=float, default=0.99)
    p.add_argument("--window", type=int, default=80)
    p.add_argument("--cos-min", type=float, default=-0.2)
    p.add_argument("--ratio-max", type=float, default=3.0)
    args = p.parse_args()
    clients = load_ae_clients(args.frac)
    prm = DetectParams(q=args.q, window=args.window)
    cfg = ae_config(defence="proposed", rounds=20, seed=1, lr=args.lr, cos_min=args.cos_min, ratio_max=args.ratio_max)
    out = {"settings": {**vars(args)}}

    # 1. gap ------------------------------------------------------------------------------------------------
    r = run_ae_simulation(clients, cfg, prm, eval_split="test")
    model, scale = model_from(r), r["scale"]
    benign_err = {
        "train": float(np.mean([row_errors(model, scale.apply(c.x_train)).mean() for c in clients])),
        "val": float(np.mean([row_errors(model, scale.apply(c.x_val_benign)).mean() for c in clients])),
    }
    te = []
    for c in clients:
        x, y = c.split("test")
        y = np.asarray(y)
        idx = np.flatnonzero(y == BENIGN)[::10]
        te.append(row_errors(model, scale.apply(np.asarray(x[idx]))).mean())
    benign_err["test"] = float(np.mean(te))
    out["mean_benign_error"] = benign_err
    out["auc"] = {}
    for split in ("val", "test"):
        out["auc"][split] = evaluate(model, scale, r["threshold"], clients, prm, split, 0.25 if split == "val" else 1.0)["auc"]
    # train-side AUC: training benign rows against the attack rows that were held aside in the same split
    tb = np.concatenate([row_errors(model, scale.apply(c.x_train)) for c in clients])
    ta = np.concatenate([row_errors(model, scale.apply(c.x_attack)) for c in clients])
    out["auc"]["train"] = float(roc_auc_score(np.r_[np.zeros(len(tb)), np.ones(len(ta))], np.r_[tb, ta]))
    out["test_final"] = {k: v for k, v in r["final"]["smoothed"].items() if k != "devices"}
    print("gap", out["mean_benign_error"], out["auc"], flush=True)

    # 2. control: train on attack rows only ------------------------------------------------------------------
    poisoned = [type(c)(c.device, c.x_attack, c.x_attack, c.y_attack, c.x_val_benign, c.base) for c in clients]
    rc = run_ae_simulation(poisoned, cfg, prm, eval_split="val", eval_frac=0.25)
    out["control_trained_on_attacks_only"] = {"auc": rc["final"]["auc"], "note": "benign traffic is now the 'unusual' class, so AUC should fall well below 0.5"}
    print("control", out["control_trained_on_attacks_only"], flush=True)

    # 3. exact duplicates between train and test --------------------------------------------------------------
    share = {c: [0, 0] for c in range(len(CLASSES))}
    for d in DEVICE_IDS:
        base = PROCESSED_DIR / f"device_{d}"
        xtr, ytr = np.load(base / "X_train.npy", mmap_mode="r"), np.asarray(np.load(base / "y_train.npy", mmap_mode="r"))
        xte, yte = np.load(base / "X_test.npy", mmap_mode="r"), np.asarray(np.load(base / "y_test.npy", mmap_mode="r"))
        for cls in range(len(CLASSES)):
            a, b = np.flatnonzero(ytr == cls), np.flatnonzero(yte == cls)
            if len(a) == 0 or len(b) == 0:
                continue
            b = b[:: max(1, len(b) // 20000)]
            seen = {row.tobytes() for row in np.asarray(xtr[a[:: max(1, len(a) // 40000)]])}
            share[cls][0] += sum(row.tobytes() in seen for row in np.asarray(xte[b]))
            share[cls][1] += len(b)
    out["test_rows_with_exact_train_duplicate"] = {CLASSES[c]: (v[0] / v[1] if v[1] else None) for c, v in share.items()}
    print("dupes", out["test_rows_with_exact_train_duplicate"], flush=True)

    # 4. leave one device out ---------------------------------------------------------------------------------
    lodo = {}
    for held in DEVICE_IDS:
        train = [c for c in clients if c.device != held]
        r8 = run_ae_simulation(train, cfg, prm, eval_split=None)
        res = evaluate(model_from(r8), r8["scale"], r8["threshold"], [c for c in clients if c.device == held], prm, "test", 1.0)
        s = res["smoothed"]
        lodo[str(held)] = {"auc": res["auc"], "detection_rate": s["detection_rate"], "detection_rate_excl_frozen": s["detection_rate_excl_frozen"], "false_positive_rate": s["false_positive_rate"]}
        print("held out", held, lodo[str(held)], flush=True)
    out["leave_one_device_out"] = lodo
    save_json("checks.json", out)


if __name__ == "__main__":
    main()
