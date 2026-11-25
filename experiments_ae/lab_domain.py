"""How different is lab traffic from N-BaIoT, and what does a dataset-trained autoencoder do on it?

Writes artifacts/results_lab/domain_shift.json. The point is to measure the shift, not to claim either side is "right":
the lab is a model of IoT traffic written for this project, N-BaIoT is a recording of real devices.
"""
from __future__ import annotations

import json

import numpy as np
from sklearn.metrics import roc_auc_score

from bcfl_ids.config import ARTIFACTS_DIR, BENIGN, DEVICE_IDS, PROCESSED_DIR
from live.extractor import NAMES
from live.scoring import ModelBundle, Scorer

from .lab_eval import LAB_DIR, load_split

OUT = ARTIFACTS_DIR / "results_lab"


def sample_benign(base, split: str, per_device: int, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    parts = []
    for d in DEVICE_IDS:
        x = np.load(base / f"device_{d}" / f"X_{split}.npy", mmap_mode="r")
        y = np.asarray(np.load(base / f"device_{d}" / f"y_{split}.npy", mmap_mode="r"))
        idx = np.flatnonzero(y == BENIGN)
        idx = np.sort(rng.choice(idx, size=min(per_device, len(idx)), replace=False))
        parts.append(np.asarray(x[idx], dtype=np.float32))
    return np.concatenate(parts)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    ds = sample_benign(PROCESSED_DIR, "train", 20000)
    lab = sample_benign(LAB_DIR, "train", 20000)
    lo, hi = np.percentile(ds, 5, axis=0), np.percentile(ds, 95, axis=0)
    med = np.median(lab, axis=0)
    outside = (med < lo) | (med > hi)
    cols = np.std(lab, axis=0) > 1e-9
    worst = np.argsort(-np.abs(med - np.median(ds, axis=0)) / (np.std(ds, axis=0) + 1e-6))[:8]
    scorer = Scorer(ModelBundle.load())
    e_lab, e_ds = scorer.errors(lab), scorer.errors(ds)
    thr = scorer.threshold
    # dataset-trained model on lab test: benign vs attack rows, time order not needed for the raw (per row) verdict
    xs, ys = [], []
    for d in DEVICE_IDS:
        x, y, _ = load_split(d, "test")
        sel = np.arange(0, len(y), 5)
        xs.append(np.asarray(x[sel])); ys.append(y[sel])
    xt, yt = np.concatenate(xs), np.concatenate(ys)
    et = scorer.errors(xt)
    res = {
        "rows": {"dataset_benign": len(ds), "lab_benign": len(lab)},
        "features_where_lab_median_is_outside_dataset_p5_p95": {"count": int(outside.sum()), "of": len(NAMES), "constant_in_lab": int((~cols).sum())},
        "most_shifted_features": [{"feature": NAMES[i], "lab_median": float(med[i]), "dataset_median": float(np.median(ds[:, i])), "dataset_p5_p95": [float(lo[i]), float(hi[i])]} for i in worst],
        "dataset_model": {
            "threshold": thr,
            "mean_error": {"dataset_benign": float(e_ds.mean()), "lab_benign": float(e_lab.mean())},
            "flag_rate_raw": {"dataset_benign": float((e_ds > thr).mean()), "lab_benign": float((e_lab > thr).mean())},
            "auc_on_lab_test": float(roc_auc_score(yt != BENIGN, et)),
            "lab_test_benign_flagged": float((et[yt == BENIGN] > thr).mean()),
            "lab_test_attack_flagged": float((et[yt != BENIGN] > thr).mean()),
        },
    }
    (OUT / "domain_shift.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
