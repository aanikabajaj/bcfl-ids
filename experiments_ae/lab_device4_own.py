"""Device 4: a model fitted to that device's own normal traffic (own feature scale, own autoencoder, own threshold) instead of the shared lab model.
Rules compared on validation (budget in false alerts/h), then reported per attack on test: row vote at several threshold quantiles, and the rolling-median rule.
Run: python -m experiments_ae.lab_device4_own [--device 4] [--epochs 15] [--seed 0]
"""
from __future__ import annotations

import argparse
import json
from itertools import product

import numpy as np
import torch

from bcfl_ae.model import Autoencoder, row_errors
from bcfl_ids.config import ARTIFACTS_DIR, BENIGN
from bcfl_ids.scaler import Scale, client_stats, aggregate_pooled
from experiments_ae.lab_device4_median import measure as med_measure, rolling_median_alert
from experiments_ae.lab_device4_diag import measure as vote_measure
from experiments_ae.lab_eval import COOLDOWN, LAB_DIR, load_split
import experiments_ae.lab_device4_diag as dg


class Own:
    def __init__(self, scale, model):
        self.scale, self.model = scale, model

    def errors(self, x):
        return row_errors(self.model, self.scale.apply(np.asarray(x, dtype=np.float32)))


def fit(d, epochs, seed, max_rows=80_000):
    x, y, _ = load_split(d, "train")
    x = np.asarray(x)[np.asarray(y) == BENIGN]
    rng = np.random.default_rng(seed)
    if len(x) > max_rows:
        x = x[rng.choice(len(x), max_rows, replace=False)]
    scale = aggregate_pooled([client_stats(x)])
    xs = torch.from_numpy(scale.apply(x))
    torch.manual_seed(seed)
    m = Autoencoder()
    opt = torch.optim.Adam(m.parameters(), 1e-3)
    for _ in range(epochs):
        perm = torch.randperm(len(xs))
        for i in range(0, len(xs), 512):
            b = xs[perm[i : i + 512]]
            loss = ((m(b) - b) ** 2).mean()
            opt.zero_grad(); loss.backward(); opt.step()
    m.eval()
    return Own(scale, m)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", type=int, default=4)
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--budget", type=float, default=6.0)
    a = ap.parse_args()
    d = a.device
    own = fit(d, a.epochs, a.seed)
    tr, va, te = dg.prep(own, d, "train"), dg.prep(own, d, "val"), dg.prep(own, d, "test")
    ben_tr = tr[0][tr[1] == BENIGN]
    for name, (e, y, *_r) in (("train", tr), ("val", va), ("test", te)):
        thr = np.quantile(ben_tr, 0.99)
        print(f"{name}: benign median/q99thr {np.median(e[y == BENIGN]) / thr:.2f}, q99 {np.quantile(e[y == BENIGN], .99) / thr:.2f}; attack median {np.median(e[y > 0]) / thr:.2f}" if (y > 0).any() else f"{name}: benign median {np.median(e[y == BENIGN]) / thr:.2f}")
    res = []
    for q, vs, mr in product((0.99, 0.995, 0.999), (2.0, 5.0, 10.0), (20, 40)):
        thr = float(np.quantile(ben_tr, q))
        fv, sv, nv = vote_measure(*va[:3], va[3], va[4], thr, 80, vs, mr)
        ft, st, nt = vote_measure(*te[:3], te[3], te[4], thr, 80, vs, mr)
        res.append({"rule": f"vote q{q} {vs}s/{mr}", "val_fa_h": fv, "val_seen": sv, "test_fa_h": ft, "test_seen": st})
    thr0 = float(np.quantile(ben_tr, 0.99))
    for W in (5.0, 10.0, 20.0):
        rv, rt = rolling_median_alert(va[0], va[2], W, thr0), rolling_median_alert(te[0], te[2], W, thr0)
        for c in (0.25, 0.5, 0.75, 1.0, 1.5, 2.0):
            fv, sv, nv = med_measure(rv, va[1], va[2], va[3], va[4], c)
            ft, st, nt = med_measure(rt, te[1], te[2], te[3], te[4], c)
            res.append({"rule": f"median W{W} c{c}", "val_fa_h": fv, "val_seen": sv, "test_fa_h": ft, "test_seen": st})
    print(f"\nvalidation attacks: {va[3] and len(va[3])}; test attacks: {len(te[3])}")
    ok = sorted([r for r in res if r["val_fa_h"] <= a.budget], key=lambda r: (-r["val_seen"], r["val_fa_h"]))
    print(f"rules within validation budget {a.budget}/h (best first):")
    for r in ok[:10]:
        print(" ", r)
    (ARTIFACTS_DIR / "results_lab" / f"device{d}_own_s{a.seed}.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
