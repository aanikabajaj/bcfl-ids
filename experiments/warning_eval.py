"""The verdict warnings (bcfl_ids/reliability.py) judged once on the test split, with models trained with seeds 1-3.

References come from the training and validation parts only. Also: random noise, and a model that never saw
mirai_udpplain. Writes artifacts/results/warning_eval.json. Run `python -m experiments.warning_eval`.
"""
from __future__ import annotations

import numpy as np
import torch

from bcfl_ids.config import BENIGN, CLASSES, RESULTS_DIR, SimConfig
from bcfl_ids.data import load_clients
from bcfl_ids.model import Detector, load_flat
from bcfl_ids.reliability import WARN_BELOW, fit
from bcfl_ids.simulator import run_simulation

from .common import save_json

UNSEEN = CLASSES.index("mirai_udpplain")


def auroc(score: np.ndarray, wrong: np.ndarray) -> float:
    _, inv, counts = np.unique(score, return_inverse=True, return_counts=True)
    ranks = (np.cumsum(counts) - (counts - 1) / 2.0)[inv]
    n = int(wrong.sum())
    return float((ranks[wrong].sum() - n * (n + 1) / 2) / (n * (len(wrong) - n)))


@torch.no_grad()
def probabilities(model, x: np.ndarray) -> np.ndarray:
    return np.concatenate([torch.softmax(model(torch.from_numpy(x[i : i + 100_000])), 1).numpy() for i in range(0, len(x), 100_000)])


def rows(clients, scale):
    return np.concatenate([scale.apply(np.asarray(c.x_test)) for c in clients]), np.concatenate([np.asarray(c.y_test).astype(np.int64) for c in clients])


def trained(clients, val_clients, seed):
    r = run_simulation(clients, SimConfig(seed=seed), eval_every=1000)
    model = Detector()
    load_flat(model, r["weights"])
    model.eval()
    scale = r["scale"]
    train_x = np.concatenate([scale.apply(np.asarray(c.x_train)) for c in clients])
    train_y = np.concatenate([np.asarray(c.y_train).astype(np.int64) for c in clients])
    ref_x, ref_y = rows(val_clients, scale)
    return model, scale, fit(train_x, train_y, ref_x, ref_y, probabilities(model, ref_x))


def judge(model, reliability, x, y) -> dict:
    p = probabilities(model, x)
    predicted, confidence = p.argmax(1), p.max(1)
    wrong = predicted != y
    share = reliability.right_share(predicted, confidence)
    far = reliability.distance(x, predicted) > reliability.limit
    warn = far | (share < WARN_BELOW)
    binary_wrong = (predicted != BENIGN) != (y != BENIGN)
    return {
        "records": int(len(y)), "wrong_share": float(wrong.mean()), "warned_share": float(warn.mean()),
        "wrong_among_warned": float(wrong[warn].mean()), "wrong_among_rest": float(wrong[~warn].mean()),
        "wrong_verdicts_warned": float(warn[wrong].mean()), "right_verdicts_warned": float(warn[~wrong].mean()),
        "attack_vs_benign_wrong_warned": float(warn[binary_wrong].mean()) if binary_wrong.any() else None,
        "auroc_record": auroc(1 - share, wrong), "auroc_confidence": auroc(1 - confidence, wrong),
        "stated_vs_actual_gap": float(sum(abs(share[share == v].mean() - (~wrong[share == v]).mean()) * (share == v).mean() for v in np.unique(share))),
        "confidence_vs_actual_gap": float(sum(abs(confidence[m].mean() - (~wrong[m]).mean()) * m.mean() for m in
                                              ((confidence > a) & (confidence <= a + 1 / 15) for a in np.arange(15) / 15) if m.any())),
        "unfamiliar_share": float(far.mean()),
    }


def main() -> None:
    torch.set_num_threads(6)
    train = load_clients(frac=0.05, split="test")
    val = load_clients(frac=0.05, split="val")
    out: dict = {"warn_below": WARN_BELOW, "seeds": {}}
    rng = np.random.default_rng(0)
    noise = rng.uniform(-10, 10, (5000, 115)).astype(np.float32)
    for seed in (1, 2, 3):
        model, scale, reliability = trained(train, val, seed)
        x, y = rows(train, scale)
        result = judge(model, reliability, x, y)
        p = probabilities(model, noise)
        result["noise_warned"] = float(((reliability.distance(noise, p.argmax(1)) > reliability.limit) | (reliability.right_share(p.argmax(1), p.max(1)) < WARN_BELOW)).mean())

        # a family the model never saw, in training or in the reference rows
        def without(clients):
            kept = []
            for c in clients:
                keep = np.asarray(c.y_train) != UNSEEN
                test_keep = np.asarray(c.y_test) != UNSEEN
                kept.append(type(c)(c.device, np.asarray(c.x_train)[keep], np.asarray(c.y_train)[keep], c.x_test, c.y_test) if clients is train
                            else type(c)(c.device, np.asarray(c.x_train)[keep], np.asarray(c.y_train)[keep], np.asarray(c.x_test)[test_keep], np.asarray(c.y_test)[test_keep]))
            return kept

        m2, scale2, reliability2 = trained(without(train), without(val), seed)
        x2, y2 = rows(train, scale2)
        only = y2 == UNSEEN
        p = probabilities(m2, x2[only])
        warn = (reliability2.distance(x2[only], p.argmax(1)) > reliability2.limit) | (reliability2.right_share(p.argmax(1), p.max(1)) < WARN_BELOW)
        benign = p.argmax(1) == BENIGN
        result["unseen_family"] = {"records": int(only.sum()), "warned": float(warn.mean()), "called_benign": float(benign.mean()),
                                   "benign_calls_warned": float(warn[benign].mean()) if benign.any() else None}
        out["seeds"][str(seed)] = result
        print(seed, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in result.items()}, flush=True)
        save_json("warning_eval.json", out)
    print("saved", RESULTS_DIR / "warning_eval.json")


if __name__ == "__main__":
    main()
