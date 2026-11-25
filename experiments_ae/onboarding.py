"""How much of its own normal traffic does a new network need before a model works there?

A model trained on another network (the simulated lab) flags almost every normal container row (docs/RESULTS_LAB.md), so each
deployment needs its own model. This trains the autoencoder on a growing share of the container lab's own normal training traffic
and tests on the held-out window. Uses the capture analysed by `python -m live.docker_lab analyse` (data/dockerlab).
Writes artifacts/results_lab/onboarding.json.
"""
from __future__ import annotations

import json

import numpy as np

from bcfl_ae.data import load_ae_clients
from bcfl_ae.detect import DetectParams
from bcfl_ae.federated import ae_config, run_ae_simulation
from bcfl_ids.config import ARTIFACTS_DIR, ROOT
from experiments_ae.lab_ae import model_from
from experiments_ae.lab_eval import evaluate_lab, load_split
from live.docker_lab import DEVICES, ROWS

VOTE = {"vote_seconds": 2.0, "min_rows": 20}


def main() -> None:
    ids = list(DEVICES)
    # minutes of normal training traffic per device in the capture
    mins = []
    for k in ids:
        x, y, t = load_split(k, "train", ROWS)
        m = np.asarray(y) == 0
        mins.append(float((np.asarray(t)[m].max() - np.asarray(t)[m].min()) / 60.0) if m.any() else 0.0)
    full_minutes = float(np.mean(mins))
    out = {"normal_training_minutes_per_device_in_capture": full_minutes, "runs": []}
    for frac in (0.05, 0.1, 0.25, 0.5, 1.0):
        clients = load_ae_clients(frac, base=ROWS, devices=ids)
        rows = int(sum(len(c.x_train) if hasattr(c, "x_train") else 0 for c in clients))
        r = run_ae_simulation(clients, ae_config(defence="fedavg", rounds=20, seed=1, lr=1e-3, local_epochs=3), DetectParams(q=0.99, window=80), eval_split=None)
        model, scale = model_from(r["weights"]), r["scale"]
        test = evaluate_lab(model, scale, r["threshold"], 80, "test", base=ROWS, devices=ids, **VOTE)
        s = test["smoothed"]
        rec = {"share_of_normal_training_traffic": frac, "approx_minutes_per_device": round(frac * full_minutes, 1), "training_rows": rows, "auc": test["auc"],
               "detection": s["detection_rate"], "false_positive_rate": s["false_positive_rate"], "mcc": s["mcc"]}
        out["runs"].append(rec)
        print(json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in rec.items()}), flush=True)
    (ARTIFACTS_DIR / "results_lab" / "onboarding.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
