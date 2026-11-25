"""Time-ordered evaluation on the lab recordings.

Unlike bcfl_ae.detect.evaluate (which treats each run of equal labels as its own stream, as in the dataset), the lab
split keeps benign and attack traffic interleaved in real time, so here the smoothing vote runs continuously across
the whole stream and the detection delay of every scripted attack can be measured.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

from bcfl_ae.detect import causal_vote
from bcfl_ae.model import row_errors
from bcfl_ids.config import BENIGN, CLASSES, DEVICE_IDS, ROOT
from bcfl_ids.scaler import Scale
from live.scoring import timed_vote

LAB_DIR = ROOT / "data" / "lab"
COOLDOWN = 10.0   # same value as live.lab.COOLDOWN


def load_split(device: int, split: str, base: Path = LAB_DIR):
    d = base / f"device_{device}"
    return np.load(d / f"X_{split}.npy", mmap_mode="r"), np.load(d / f"y_{split}.npy"), np.load(d / f"t_{split}.npy")


def evaluate_lab(model, scale: Scale, threshold, window: int, split: str = "test", base: Path = LAB_DIR, devices=DEVICE_IDS,
                 vote_seconds: float | None = None, min_rows: int = 1) -> dict:
    """`threshold` is one number for every device, or a dict {device: threshold} for per-device calibration.
    With `vote_seconds` the smoothing vote looks at the last `vote_seconds` of rows (at most `window`, at least `min_rows`)."""
    raw = np.zeros((len(CLASSES), 2), dtype=np.int64)
    smo = np.zeros_like(raw)
    per_device, scores, labels, delays = {}, [], [], []
    benign_seconds = alerts_in_benign = 0.0
    for d in devices:
        x, y, t = load_split(d, split, base)
        errs = row_errors(model, scale.apply(np.asarray(x)))
        thr_d = threshold[d] if isinstance(threshold, dict) else threshold
        flags = errs > thr_d
        sm = timed_vote(t, flags, window, vote_seconds, min_rows) if vote_seconds else causal_vote(flags, window)
        segs = json.loads((base / f"device_{d}" / "segments.json").read_text())
        lo_t, hi_t = (float(t[0]), float(t[-1])) if len(t) else (0.0, 0.0)
        busy = sum(min(s["end"] + COOLDOWN, hi_t) - max(s["start"], lo_t) for s in segs["segments"] if s["start"] < hi_t and s["end"] + COOLDOWN > lo_t)
        quiet_s = max(hi_t - lo_t - busy, 1.0)
        onsets = sm & ~np.concatenate([[False], sm[:-1]]) & (y == BENIGN)
        benign_seconds += quiet_s
        alerts_in_benign += int(onsets.sum())
        db = np.zeros((2, 2), dtype=np.int64)  # [benign, attack] x [not flagged, flagged] on the smoothed verdict
        for k in range(len(CLASSES)):
            m = y == k
            if m.any():
                raw[k, 1] += int(flags[m].sum()); raw[k, 0] += int((~flags[m]).sum())
                smo[k, 1] += int(sm[m].sum()); smo[k, 0] += int((~sm[m]).sum())
                db[int(k != BENIGN), 1] += int(sm[m].sum()); db[int(k != BENIGN), 0] += int((~sm[m]).sum())
        per_device[str(d)] = {"detection_rate": float(db[1, 1] / db[1].sum()) if db[1].sum() else None,
                              "false_positive_rate": float(db[0, 1] / db[0].sum()) if db[0].sum() else None,
                              "benign_rows": int(db[0].sum()), "false_alerts_per_hour": float(onsets.sum() / (quiet_s / 3600.0))}
        keep = y >= 0   # cool-down rows (-1) pass through the vote but are not scored
        scores.append(errs[keep]); labels.append(y[keep] != BENIGN)
        lo, hi = lo_t, hi_t
        for s in segs["segments"]:
            if lo <= s["start"] <= hi:
                inside = (t >= s["start"]) & (t < s["end"])
                if not inside.any():
                    continue
                idx = np.flatnonzero(inside & sm)
                delays.append({"device": d, "kind": s["kind"], "variant": s["variant"], "intensity": round(s["intensity"], 3),
                               "rows": int(inside.sum()), "detected": bool(len(idx)), "delay_s": float(t[idx[0]] - s["start"]) if len(idx) else None,
                               "share_flagged": float(sm[inside].mean())})

    def summarise(cube):
        tp, fn = int(cube[1:, 1].sum()), int(cube[1:, 0].sum())
        fp, tn = int(cube[BENIGN, 1]), int(cube[BENIGN, 0])
        denom = math.sqrt(float(tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
        return {"detection_rate": tp / (tp + fn) if tp + fn else None, "false_positive_rate": fp / (fp + tn) if fp + tn else None,
                "precision": tp / (tp + fp) if tp + fp else None, "mcc": (tp * tn - fp * fn) / denom if denom else 0.0,
                "tp": tp, "fn": fn, "fp": fp, "tn": tn,
                "per_family_detection": {CLASSES[k]: float(cube[k, 1] / cube[k].sum()) for k in range(1, len(CLASSES)) if cube[k].sum()}}

    yy = np.concatenate(labels)
    out = {"split": split, "threshold": ({str(k): float(v) for k, v in threshold.items()} if isinstance(threshold, dict) else float(threshold)), "window": window,
           "raw": summarise(raw), "smoothed": summarise(smo), "per_device": per_device, "delays": delays,
           "false_alerts_per_hour_per_device": float(alerts_in_benign / (benign_seconds / 3600.0)) if benign_seconds else None}
    out["auc"] = float(roc_auc_score(yy, np.concatenate(scores))) if 0 < yy.sum() < len(yy) else None
    det = [x for x in delays if x["detected"]]
    out["delay_summary"] = {"segments": len(delays), "detected": len(det),
                            "median_delay_s": float(np.median([x["delay_s"] for x in det])) if det else None,
                            "p95_delay_s": float(np.percentile([x["delay_s"] for x in det], 95)) if det else None}
    return out
