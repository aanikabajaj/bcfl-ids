"""Fit one detector per phone on the first part of the normal hour, then count false alarms on the unseen rest.

Also scores the same unseen rest with the shared lab autoencoder (artifacts/ae_lab) for comparison.
Split by time: train 0-50 %, gap 5 %, test last 45 %. Saves artifacts/real_models/<phone>/ (new folder; nothing existing is touched).
Run: python -m real_device.fit_eval_normal --features real_device/captures/normal1/features.npz --out real_device/captures/normal1/normal_eval.json
"""
from __future__ import annotations

import argparse
import json

import numpy as np

from bcfl_ids.config import ARTIFACTS_DIR
from live.own_model import fit_own, save_own
from live.scoring import ModelBundle, Scorer, TimedVote

REAL_DIR = ARTIFACTS_DIR / "real_models"


def alerts(scorer: Scorer, x, t, vote_seconds=2.0, window=80, min_rows=20):
    err = scorer.errors(x)
    raw = err > scorer.threshold
    al = TimedVote(window, vote_seconds, min_rows).push_many(t, raw)
    starts = int(np.sum(al[1:] & ~al[:-1]) + (1 if al[0] else 0))   # separate alerts, not alert rows
    return {"rows": int(len(x)), "raw_flag_rate": float(raw.mean()), "alert_rows": int(al.sum()), "alerts": starts}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    z = np.load(a.features)
    names = sorted({k[:-2] for k in z.files if k.endswith("_x")})
    res = {}
    lab = None
    try:
        lab = Scorer(ModelBundle.load(ARTIFACTS_DIR / "ae_lab"))
    except Exception as e:  # lab model missing: report that, carry on
        res["_lab_model_error"] = repr(e)
    for n in names:
        x, t = z[f"{n}_x"], z[f"{n}_t"]
        order = np.argsort(t); x, t = x[order], t[order]
        span = t[-1] - t[0]
        tr = t < t[0] + 0.50 * span
        te = t >= t[0] + 0.55 * span
        w, mean, std, thr, meta = fit_own(x[tr])
        save_own(REAL_DIR / n, w, mean, std, thr, meta)
        sc = Scorer(ModelBundle.load(REAL_DIR / n))
        hours = float(t[te][-1] - t[te][0]) / 3600
        own = alerts(sc, x[te], t[te])
        r = {"train_rows": int(tr.sum()), "test_rows": int(te.sum()), "test_hours": hours, "threshold": thr, "own": own,
             "own_alerts_per_hour": own["alerts"] / hours}
        if lab is not None:
            lb = alerts(lab, x[te], t[te], vote_seconds=2.0)
            r["lab_model"] = lb; r["lab_alerts_per_hour"] = lb["alerts"] / hours
        res[n] = r
        print(n, json.dumps(r, indent=1), flush=True)
    json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
