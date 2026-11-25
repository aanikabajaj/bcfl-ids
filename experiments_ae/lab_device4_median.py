"""Device 4 (baby monitor): its normal bursts push many rows above the global threshold (benign median 0.13x threshold, q99 3.4x; attacks sit at 1.4x),
so a row-fraction vote cannot separate them. Try a sustained-level rule: alert when the rolling MEDIAN error over the last W seconds exceeds c x threshold.
Bursts (short, most rows normal) leave the median low; a flood moves it. (W, c) is chosen on validation; test shows the result per attack.
Run: python -m experiments_ae.lab_device4_median [--device 4] [--budget 6]
"""
from __future__ import annotations

import argparse
import json
from itertools import product

import numpy as np

from bcfl_ids.config import ARTIFACTS_DIR, BENIGN
from experiments_ae.lab_device4_diag import prep
from live.scoring import ModelBundle, Scorer


def rolling_median_alert(errs, t, W, thr):
    """Causal: for each row the median error of rows in (t-W, t], needing at least 5 rows; returns the ratio to thr."""
    start = np.searchsorted(t, t - W, side="right")
    out = np.zeros(len(t))
    # step through bins of 1 s to keep it fast: compute at the last row of each second, then carry forward
    sec = np.floor(t).astype(np.int64)
    last = np.flatnonzero(np.concatenate([sec[1:] != sec[:-1], [True]]))
    vals = np.zeros(len(last))
    for k, i in enumerate(last):
        w = errs[start[i] : i + 1]
        vals[k] = np.median(w) if len(w) >= 5 else 0.0
    idx = np.searchsorted(last, np.arange(len(t)), side="left")
    return vals[idx] / thr


def measure(ratio, y, t, segs, quiet_h, c, D=0.0):
    sm = ratio > c
    onsets = sm & ~np.concatenate([[False], sm[:-1]]) & (y == BENIGN)
    seen = sum(bool((sm & (t >= s["start"]) & (t < s["end"])).any()) for s in segs)
    return float(onsets.sum() / quiet_h), seen, len(segs)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", type=int, default=4)
    ap.add_argument("--budget", type=float, default=6.0)
    a = ap.parse_args()
    b = ModelBundle.load(ARTIFACTS_DIR / "ae_lab")
    sc = Scorer(b)
    d = a.device
    va, te = prep(sc, d, "val"), prep(sc, d, "test")
    res = []
    for W in (2.0, 5.0, 10.0, 20.0):
        rv = rolling_median_alert(va[0], va[2], W, sc.threshold)
        rt = rolling_median_alert(te[0], te[2], W, sc.threshold)
        for c in (0.25, 0.5, 0.75, 1.0, 1.25):
            fv, sv, nv = measure(rv, va[1], va[2], va[3], va[4], c)
            ft, st, nt = measure(rt, te[1], te[2], te[3], te[4], c)
            res.append({"W": W, "c": c, "val_fa_h": fv, "val_seen": f"{sv}/{nv}", "test_fa_h": ft, "test_seen": f"{st}/{nt}"})
            print(res[-1], flush=True)
    ok = [r for r in res if r["val_fa_h"] <= a.budget]
    print("\nmeeting validation budget, best by validation attacks noticed:")
    for r in sorted(ok, key=lambda r: -int(r["val_seen"].split("/")[0]))[:6]:
        print(" ", r)
    (ARTIFACTS_DIR / "results_lab" / f"device{d}_median.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
