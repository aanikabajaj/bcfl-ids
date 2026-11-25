"""Calibrate the trust-gate limits for autoencoder updates, on the VALIDATION split and calibration seeds only.

Autoencoder updates have different cosine and size distributions from the classifier's, so the classifier's
limits (cosine 0.1, size ratio 2.0) are not reused blindly.
"""
from __future__ import annotations

import argparse

import numpy as np

from bcfl_ae.data import load_ae_clients
from bcfl_ae.detect import DetectParams
from bcfl_ae.federated import ae_config, run_ae_simulation

from .common import save_json

SEEDS = (101, 102)
PCT = [0, 0.1, 1, 5, 50, 95, 99, 99.9, 100]


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--frac", type=float, default=0.10)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--epochs", type=int, default=1)
    p.add_argument("--rounds", type=int, default=20)
    args = p.parse_args()
    clients = load_ae_clients(args.frac)
    kw = dict(lr=args.lr, local_epochs=args.epochs)
    out = {"frac": args.frac, "seeds": SEEDS, **kw}

    cos, ratio = [], []
    for seed in SEEDS:  # honest clients, nothing rejected, so we see the natural spread
        r = run_ae_simulation(clients, ae_config(defence="fedavg", rounds=args.rounds, seed=seed, cos_min=-2, ratio_max=1e9, **kw), DetectParams(), eval_split=None)
        cos += [x["cosine"] for x in r["records"]]
        ratio += [x["norm_ratio"] for x in r["records"]]
    out["honest_cosine_percentiles"] = dict(zip(map(str, PCT), np.percentile(cos, PCT).tolist()))
    out["honest_ratio_percentiles"] = dict(zip(map(str, PCT), np.percentile(ratio, PCT).tolist()))
    out["honest_client_rounds"] = len(cos)
    print("cos", out["honest_cosine_percentiles"], flush=True)
    print("ratio", out["honest_ratio_percentiles"], flush=True)

    out["attacked"] = {}
    for attack in ("sign_flip", "scaling", "label_flip", "random_weights", "targeted_evasion", "lie", "minmax", "fang_trim", "adaptive_gate"):
        r = run_ae_simulation(clients, ae_config(defence="fedavg", attack=attack, n_attackers=3, rounds=8, seed=101, **kw), DetectParams(), eval_split=None)
        bad = [x for x in r["records"] if x["malicious"]]
        out["attacked"][attack] = {"cos_median": float(np.median([x["cosine"] for x in bad])), "ratio_median": float(np.median([x["norm_ratio"] for x in bad]))}
        print(attack, out["attacked"][attack], flush=True)
    save_json("calibration_gate.json", out)


if __name__ == "__main__":
    main()
