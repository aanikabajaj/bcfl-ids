"""Which signal says that a verdict is likely wrong? VALIDATION part only: the first half of each device's rows (by class,
in time order) sets the references, the second half is judged. Run `python -m experiments.validation.reliability_signals`.

Signals (higher = more suspicious):
  low_confidence   1 - the model's own probability
  class_record     1 - how often this verdict was right on the reference half
  record_x_conf    the two combined: 1 - (share right among reference rows with this verdict and similar confidence)
  disagreement     share of two models trained with other seeds that give another verdict
  distance         how far the record is from the training rows of the class it was given
"""
from __future__ import annotations

import json

import numpy as np
import torch

from bcfl_ids.config import NUM_CLASSES, RUNTIME_DIR, SimConfig
from bcfl_ids.data import load_clients
from bcfl_ids.model import Detector, load_flat
from bcfl_ids.simulator import run_simulation

CONF_EDGES = (0.5, 0.7, 0.9, 0.99, 0.999)


def auroc(score: np.ndarray, wrong: np.ndarray) -> float:
    _, inv, counts = np.unique(score, return_inverse=True, return_counts=True)
    ranks = (np.cumsum(counts) - (counts - 1) / 2.0)[inv]
    n = int(wrong.sum())
    return float((ranks[wrong].sum() - n * (n + 1) / 2) / (n * (len(wrong) - n)))


@torch.no_grad()
def probabilities(model, x: np.ndarray) -> np.ndarray:
    return np.concatenate([torch.softmax(model(torch.from_numpy(x[i : i + 100_000])), 1).numpy() for i in range(0, len(x), 100_000)])


def main() -> None:
    torch.set_num_threads(6)
    clients = load_clients(frac=0.05, split="val")
    models, scale = [], None
    for seed in (1, 2, 3):
        r = run_simulation(clients, SimConfig(seed=seed), eval_every=1000)
        m = Detector()
        load_flat(m, r["weights"])
        models.append(m.eval())
        scale = r["scale"]

    ref_x, ref_y, x, y = [], [], [], []
    for c in clients:
        yy = np.asarray(c.y_test).astype(np.int64)
        first = np.zeros(len(yy), bool)
        for k in np.unique(yy):
            idx = np.flatnonzero(yy == k)
            first[idx[: len(idx) // 2]] = True
        xx = scale.apply(np.asarray(c.x_test))
        ref_x.append(xx[first]), ref_y.append(yy[first]), x.append(xx[~first]), y.append(yy[~first])
    ref_x, ref_y, x, y = (np.concatenate(a) for a in (ref_x, ref_y, x, y))

    # per class: mean and spread of the training rows (what clients could share as sums)
    tx = np.concatenate([scale.apply(np.asarray(c.x_train)) for c in clients])
    ty = np.concatenate([np.asarray(c.y_train).astype(np.int64) for c in clients])
    mu = np.stack([tx[ty == k].mean(0) for k in range(NUM_CLASSES)])
    sd = np.stack([tx[ty == k].std(0) for k in range(NUM_CLASSES)])

    def distance(rows, pred):
        return np.concatenate([np.minimum(np.abs(rows[i : i + 100_000] - mu[pred[i : i + 100_000]]) / (sd[pred[i : i + 100_000]] + 0.1), 10).mean(1) for i in range(0, len(rows), 100_000)])

    p_ref, p = probabilities(models[0], ref_x), probabilities(models[0], x)
    pred_ref, pred = p_ref.argmax(1), p.argmax(1)
    conf_ref, conf = p_ref.max(1), p.max(1)
    right_ref = pred_ref == ref_y
    wrong = pred != y
    record = np.array([right_ref[pred_ref == k].mean() if (pred_ref == k).any() else 0.0 for k in range(NUM_CLASSES)])
    band_ref, band = np.digitize(conf_ref, CONF_EDGES), np.digitize(conf, CONF_EDGES)
    table = np.full((NUM_CLASSES, len(CONF_EDGES) + 1), np.nan)
    for k in range(NUM_CLASSES):
        for b in range(len(CONF_EDGES) + 1):
            m = (pred_ref == k) & (band_ref == b)
            table[k, b] = right_ref[m].mean() if m.sum() >= 30 else record[k]
    others = [probabilities(m, x).argmax(1) for m in models[1:]]
    signals = {
        "low_confidence": 1 - conf,
        "class_record": 1 - record[pred],
        "record_x_conf": 1 - table[pred, band],
        "disagreement": np.mean([o != pred for o in others], axis=0),
        "distance": distance(x, pred),
    }
    rng = np.random.default_rng(0)
    odd = {"noise": rng.uniform(-10, 10, (5000, x.shape[1])).astype(np.float32), "all zeros": np.zeros((1, x.shape[1]), np.float32)}
    out = {"records": int(len(y)), "wrong_share": float(wrong.mean()), "signals": {}, "class_record": record.tolist()}
    print(f"{len(y)} judged records, {wrong.mean():.1%} wrong", flush=True)
    for name, s in signals.items():
        order = np.argsort(-s, kind="stable")
        flagged = np.zeros(len(s), bool)
        flagged[order[: int(0.3 * len(s))]] = True  # warn on the 30% most suspicious
        row = {"auroc": auroc(s, wrong), "wrong_among_warned": float(wrong[flagged].mean()), "wrong_among_rest": float(wrong[~flagged].mean())}
        out["signals"][name] = row
        print(f"{name:15} AUROC {row['auroc']:.3f} | warn on 30%: wrong {row['wrong_among_warned']:.1%} of warned, {row['wrong_among_rest']:.1%} of the rest", flush=True)
    limit = float(np.quantile(distance(ref_x, pred_ref), 0.99))
    out["distance_limit_99"] = limit
    out["beyond_limit"] = {"real records": float((signals["distance"] > limit).mean())}
    for name, rows in odd.items():
        out["beyond_limit"][name] = float((distance(rows, probabilities(models[0], rows).argmax(1)) > limit).mean())
    print("share beyond the 99% distance limit:", {k: round(v, 3) for k, v in out["beyond_limit"].items()}, flush=True)
    (RUNTIME_DIR / "validation").mkdir(parents=True, exist_ok=True)
    (RUNTIME_DIR / "validation" / "reliability_signals.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
