"""How far one verdict can be trusted. Two checks, both set from data the model was not trained on or from training sums:

  record      of the earlier verdicts with the same class and similar confidence, the share that was right, and what the
              records really were when the model gave that class
  unfamiliar  the record is farther from the training rows of its class than 99% of reference records are

Neither says why a verdict is wrong, and both rest on traffic resembling what they were set from.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .config import CLASSES, NUM_CLASSES

CONF_EDGES = (0.5, 0.7, 0.9, 0.99, 0.999)
WARN_BELOW = 0.9  # warn when fewer than this share of similar verdicts were right; fixed before the test split was used
MIN_ROWS = 30  # a band with fewer reference rows falls back to the class as a whole


@dataclass
class Reliability:
    right: np.ndarray  # (class, confidence band): share of reference verdicts that were right
    truth: np.ndarray  # (predicted, true): share of reference verdicts of a class that were really each class
    mean: np.ndarray  # (class, feature) of scaled training rows
    spread: np.ndarray
    limit: float

    def distance(self, x: np.ndarray, predicted: np.ndarray, chunk: int = 100_000) -> np.ndarray:
        return np.concatenate([
            np.minimum(np.abs(x[i : i + chunk] - self.mean[predicted[i : i + chunk]]) / (self.spread[predicted[i : i + chunk]] + 0.1), 10).mean(1)
            for i in range(0, len(x), chunk)])

    def right_share(self, predicted: np.ndarray, confidence: np.ndarray) -> np.ndarray:
        return self.right[predicted, np.digitize(confidence, CONF_EDGES)]

    def assess(self, x: np.ndarray, probabilities: np.ndarray) -> dict:
        """One scaled record and the model's probabilities for it, as shown beside an explanation."""
        x, p = np.atleast_2d(x), np.atleast_2d(probabilities)
        predicted = p.argmax(1)
        share = float(self.right_share(predicted, p.max(1))[0])
        unfamiliar = bool(self.distance(x, predicted)[0] > self.limit)
        k = int(predicted[0])
        others = [(CLASSES[t], float(s)) for t, s in enumerate(self.truth[k]) if t != k and s >= 0.05]
        return {
            "right_share": share,
            "unfamiliar": unfamiliar,
            "warn": bool(unfamiliar or share < WARN_BELOW),
            "often_actually": [{"class": c, "share": s} for c, s in sorted(others, key=lambda t: -t[1])[:3]],
        }

    def to_dict(self) -> dict:
        return {"right": self.right.tolist(), "truth": self.truth.tolist(), "mean": self.mean.tolist(), "spread": self.spread.tolist(), "limit": self.limit}

    @classmethod
    def from_dict(cls, d: dict) -> "Reliability":
        return cls(*(np.asarray(d[k], dtype=np.float32) for k in ("right", "truth", "mean", "spread")), float(d["limit"]))


def fit(train_x: np.ndarray, train_y: np.ndarray, ref_x: np.ndarray, ref_y: np.ndarray, ref_probabilities: np.ndarray) -> Reliability:
    """`train_*`: scaled training rows. `ref_*`: scaled rows the model did not train on, with its probabilities for them."""
    mean = np.zeros((NUM_CLASSES, train_x.shape[1]), np.float32)
    spread = np.ones_like(mean)
    for k in range(NUM_CLASSES):
        rows = train_x[train_y == k]
        if len(rows):
            mean[k], spread[k] = rows.mean(0), rows.std(0)
    predicted, confidence = ref_probabilities.argmax(1), ref_probabilities.max(1)
    band = np.digitize(confidence, CONF_EDGES)
    right = np.zeros((NUM_CLASSES, len(CONF_EDGES) + 1), np.float32)
    truth = np.zeros((NUM_CLASSES, NUM_CLASSES), np.float32)
    for k in range(NUM_CLASSES):
        of_class = predicted == k
        overall = float((ref_y[of_class] == k).mean()) if of_class.any() else 0.0  # a class never seen as a verdict earns no trust
        if of_class.any():
            truth[k] = np.bincount(ref_y[of_class], minlength=NUM_CLASSES) / of_class.sum()
        for b in range(len(CONF_EDGES) + 1):
            rows = of_class & (band == b)
            right[k, b] = (ref_y[rows] == k).mean() if rows.sum() >= MIN_ROWS else overall
    result = Reliability(right, truth, mean, spread, 0.0)
    result.limit = float(np.quantile(result.distance(ref_x, predicted), 0.99))
    return result
