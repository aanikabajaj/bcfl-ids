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
from live.scoring import ModelBundle, Scorer, TimedVote, make_vote

REAL_DIR = ARTIFACTS_DIR / "real_models"

# The default vote (800 rows / 2 s / 200 min_rows worth, via fit_own's own window=80/vote_seconds=2.0 defaults) assumes a
# fast, steady stream like the phones' video (1000+ packets/s): at that rate a 2 s window easily holds hundreds of rows.
# A quiet device like a voice assistant sends perhaps 10 packets/s, so a time-boxed window never reaches enough rows to
# vote at all - not "no attack found", structurally never able to alert. window=0 vote_seconds (falsy) switches
# live/scoring.make_vote to a plain row-count vote (live/scoring.RowVote), sized to the device's own rate instead of a
# fixed wall-clock window. Add a device's name here once its own normal packet rate is known to need this.
SPARSE_DEVICES = {"alexa": {"window": 20, "vote_seconds": 0.0, "min_rows": 1}}

# The iPhone's own normal traffic swings more over a longer stretch than the default quantile (0.9995, fit on
# one hour) covers, producing long false-alert episodes unrelated to any attack (see real_device/README.md,
# "iPhone's attacks remain unresolved"). A higher quantile raises the threshold to tolerate that swing.
Q_OVERRIDES = {"iphone": 0.9999}


def alerts(scorer: Scorer, bundle: ModelBundle, x, t):
    err = scorer.errors(x)
    raw = err > scorer.threshold
    al = make_vote(bundle).push_many(t, raw)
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
        params = {**SPARSE_DEVICES.get(n, {})}
        if n in Q_OVERRIDES:
            params["q"] = Q_OVERRIDES[n]
        w, mean, std, thr, meta = fit_own(x[tr], **params)
        # save_own has its own separate window= default (80): without passing it explicitly here, a device-specific
        # window from fit_own above (meta["params"]["window"]) would be computed but then silently NOT saved to
        # model.npz, which is what ModelBundle.load/make_vote actually reads - found exactly this happening for alexa.
        save_own(REAL_DIR / n, w, mean, std, thr, meta, window=meta["params"]["window"])
        bundle = ModelBundle.load(REAL_DIR / n)
        sc = Scorer(bundle)
        hours = float(t[te][-1] - t[te][0]) / 3600
        own = alerts(sc, bundle, x[te], t[te])
        r = {"train_rows": int(tr.sum()), "test_rows": int(te.sum()), "test_hours": hours, "threshold": thr, "own": own,
             "own_alerts_per_hour": own["alerts"] / hours}
        if lab is not None:
            lab_bundle = ModelBundle.load(ARTIFACTS_DIR / "ae_lab")
            lb = alerts(lab, lab_bundle, x[te], t[te])
            r["lab_model"] = lb; r["lab_alerts_per_hour"] = lb["alerts"] / hours
        res[n] = r
        print(n, json.dumps(r, indent=1), flush=True)
    json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
