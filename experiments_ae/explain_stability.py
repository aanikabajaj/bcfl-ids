"""Are the "most unusual features" shown with an alert stable and meaningful?

Four checks on the lab test split, using the top-5 worst-reconstructed features per alerting row (the explanation the page shows):

  within_segment   Jaccard overlap between rows of one attack window and that window's own consensus top-5
  across_windows   the same family in different windows (same device): is the explanation repeatable?
  across_families  different families on the same device: should be LOWER than the two above, otherwise the explanation says nothing
  across_models    the consensus top-5 of the original model against a federated model (another registry version), same windows

Features are also grouped by statistic family (weight, mean, std, magnitude, radius, covariance, correlation) and by time scale.
Run: python -m experiments_ae.explain_stability [--other artifacts/registry_diag_B_fixed]
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from bcfl_ids.config import ARTIFACTS_DIR, BENIGN, CLASSES, DEVICE_IDS
from experiments_ae.lab_eval import load_split
from live.federation import ModelRegistry
from live.scoring import ModelBundle, Scorer

OUT = ARTIFACTS_DIR / "results_lab" / "explain_stability.json"


def jaccard(a: set, b: set) -> float:
    return len(a & b) / len(a | b) if a | b else 1.0


@torch.no_grad()
def top_sets(scorer: Scorer, x: np.ndarray, k: int = 5) -> np.ndarray:
    xb = torch.from_numpy(scorer.scale.apply(np.asarray(x, dtype=np.float32)))
    fe = ((scorer.model(xb) - xb) ** 2)
    return fe.topk(k, dim=1).indices.numpy()


def consensus(idx: np.ndarray, k: int = 5) -> set:
    c = Counter(idx.ravel().tolist())
    return {f for f, _ in c.most_common(k)}


def windows(device: int, split: str = "test", per_family: int = 4):
    x, y, t = load_split(device, split)
    x, y = np.asarray(x), np.asarray(y)
    out, start = [], 0
    # contiguous runs of the same attack label are one window
    change = np.flatnonzero(np.diff(y) != 0) + 1
    for lo, hi in zip(np.r_[0, change], np.r_[change, len(y)]):
        k = int(y[lo])
        if k > 0 and hi - lo >= 40:
            out.append((k, lo, hi))
    return x, out


def group_of(name: str) -> tuple[str, str]:
    # N-BaIoT names look like "MI_dir_L5_weight", "HH_jit_L0.1_variance", "HpHp_L0.01_covariance"
    parts = name.split("_")
    scale = next((q for q in parts if q.startswith("L") and q[1:2].isdigit()), "?")
    return parts[-1], scale


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--base", default=str(ARTIFACTS_DIR / "ae_lab"))
    p.add_argument("--other", default="", help="a model registry folder with a federated model to compare against")
    a = p.parse_args()
    base = Scorer(ModelBundle.load(Path(a.base)))
    other = None
    if a.other:
        reg = ModelRegistry(Path(a.other))
        if reg.latest() is not None:
            other = Scorer(reg.load())
    names = base.features
    within, across_win, across_fam, across_models = [], [], [], []
    stat_counts, scale_counts = Counter(), Counter()
    per_family: dict[str, list] = {}
    for d in DEVICE_IDS:
        x, wins = windows(d)
        cons_by_win = []
        for k, lo, hi in wins:
            rows = x[lo:hi]
            errs = base.errors(rows)
            flagged = rows[errs > base.threshold]
            if len(flagged) < 20:
                continue
            tops = top_sets(base, flagged)
            cons = consensus(tops)
            within.extend(jaccard(set(r.tolist()), cons) for r in tops[:: max(1, len(tops) // 50)])
            cons_by_win.append((k, cons))
            for f in cons:
                s, sc = group_of(names[f]); stat_counts[s] += 1; scale_counts[sc] += 1
            per_family.setdefault(CLASSES[k], []).append(sorted(names[f] for f in cons))
            if other is not None:
                oe = other.errors(rows)
                of = rows[oe > other.threshold]
                if len(of) >= 20:
                    across_models.append(jaccard(cons, consensus(top_sets(other, of))))
        for i in range(len(cons_by_win)):
            for j in range(i + 1, len(cons_by_win)):
                (ki, ci), (kj, cj) = cons_by_win[i], cons_by_win[j]
                (across_win if ki == kj else across_fam).append(jaccard(ci, cj))

    def m(v):
        return {"mean": float(np.mean(v)), "n": len(v)} if v else None
    out = {"within_segment_vs_own_consensus": m(within), "same_family_different_windows": m(across_win), "different_families": m(across_fam),
           "original_vs_federated_model": m(across_models), "top5_by_statistic": dict(stat_counts.most_common()), "top5_by_time_scale": dict(scale_counts.most_common()),
           "example_consensus_by_family": {k: v[0] for k, v in per_family.items()}, "other_model": a.other or None}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, indent=2))
    print(json.dumps({k: out[k] for k in list(out)[:5]}, indent=2))


if __name__ == "__main__":
    main()
