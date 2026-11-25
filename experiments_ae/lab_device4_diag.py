"""Diagnose why device 4 (baby monitor) gets false alerts: error distributions, then cheap per-device fixes chosen on validation.

Options per device (threshold quantile of its own train errors, vote window/min_rows), then per-attack events on test.
Run: python -m experiments_ae.lab_device4_diag [--device 4]
"""
from __future__ import annotations

import argparse
import json
from itertools import product
from pathlib import Path

import numpy as np

from bcfl_ids.config import ARTIFACTS_DIR, BENIGN
from experiments_ae.lab_eval import COOLDOWN, LAB_DIR, load_split
from live.scoring import ModelBundle, Scorer, timed_vote


def prep(scorer, d, split):
    x, y, t = (np.asarray(a) for a in load_split(d, split))
    segs = [s for s in json.loads((LAB_DIR / f"device_{d}" / "segments.json").read_text())["segments"] if t[0] <= s["start"] < t[-1]]
    lo, hi = float(t[0]), float(t[-1])
    busy = sum(min(s["end"] + COOLDOWN, hi) - max(s["start"], lo) for s in segs)
    return scorer.errors(x), y, t, segs, max(hi - lo - busy, 1.0) / 3600.0


def measure(errs, y, t, segs, quiet_h, thr, window, vote_s, min_rows):
    sm = timed_vote(t, errs > thr, window, vote_s, min_rows)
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
    p = b.meta["params"]
    d = a.device
    tr = prep(sc, d, "train"); va = prep(sc, d, "val"); te = prep(sc, d, "test")
    for name, (e, y, *_r) in (("train", tr), ("val", va), ("test", te)):
        ben, att = e[y == BENIGN], e[y > 0]
        print(f"{name}: benign n={len(ben)} median/thr {np.median(ben) / sc.threshold:.2f} q99/thr {np.quantile(ben, .99) / sc.threshold:.2f} "
              f"| attack n={len(att)} median/thr {np.median(att) / sc.threshold:.2f}" if len(att) else f"{name}: benign n={len(ben)} median/thr {np.median(ben) / sc.threshold:.2f} q99/thr {np.quantile(ben, .99) / sc.threshold:.2f}")
    ben_tr = tr[0][tr[1] == BENIGN]
    res = []
    for q, vs, mr in product((0.99, 0.995, 0.999, 0.9999), (2.0, 5.0, 10.0), (20, 40, 80)):
        thr = float(np.quantile(ben_tr, q)) * (1.0 if q <= 0.99 else 1.0)
        thr = max(thr, 1e-9)
        fv, sv, nv = measure(*va[:3], va[3], va[4], thr, b.window, vs, mr)
        ft, st, nt = measure(*te[:3], te[3], te[4], thr, b.window, vs, mr)
        res.append({"q": q, "vote_s": vs, "min_rows": mr, "thr_ratio": thr / sc.threshold, "val_fa_h": fv, "val_seen": f"{sv}/{nv}", "test_fa_h": ft, "test_seen": f"{st}/{nt}"})
    ok = [r for r in res if r["val_fa_h"] <= a.budget]
    print("\nbaseline (global threshold, vote 2s/20):", measure(*te[:3], te[3], te[4], sc.threshold, b.window, 2.0, 20))
    print(f"settings meeting validation budget {a.budget}/h:")
    for r in sorted(ok, key=lambda r: -int(r["val_seen"].split("/")[0]))[:12]:
        print(" ", r)
    (ARTIFACTS_DIR / "results_lab" / f"device{d}_diag.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
