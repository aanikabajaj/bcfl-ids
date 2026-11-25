"""Streaming scorer: a versioned autoencoder plus per-stream smoothing. No web code here, so it is easy to test."""
from __future__ import annotations

import json
import threading
from collections import deque
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from bcfl_ae.model import Autoencoder
from bcfl_ids.config import ARTIFACTS_DIR
from bcfl_ids.model import load_flat
from bcfl_ids.scaler import Scale

AE_DIR = ARTIFACTS_DIR / "ae"


@dataclass
class ModelBundle:
    weights: np.ndarray
    mean: np.ndarray
    std: np.ndarray
    threshold: float
    window: int
    meta: dict
    features: list[str]

    @classmethod
    def load(cls, directory: Path = AE_DIR) -> "ModelBundle":
        z = np.load(directory / "model.npz")
        meta = json.loads((directory / "meta.json").read_text())
        return cls(z["weights"], z["mean"], z["std"], float(z["threshold"]), int(z["window"]), meta, json.loads((directory / "features.json").read_text()))


class Scorer:
    """Holds the live model. `swap` replaces it atomically, so a new federated round can go live without a restart."""

    def __init__(self, bundle: ModelBundle) -> None:
        self._lock = threading.Lock()
        self.version = 0
        self._install(bundle)

    def _install(self, b: ModelBundle) -> None:
        model = Autoencoder()
        load_flat(model, torch.from_numpy(np.asarray(b.weights, dtype=np.float32)))
        model.eval()
        with self._lock:
            self.model, self.scale, self.threshold, self.window, self.meta, self.features = model, Scale(b.mean, b.std), b.threshold, b.window, b.meta, b.features
            self.version += 1

    def swap(self, bundle: ModelBundle) -> int:
        self._install(bundle)
        return self.version

    @torch.no_grad()
    def errors(self, x_logged: np.ndarray) -> np.ndarray:
        """Reconstruction error per record. `x_logged` is already signed-log transformed, as in the dataset pipeline."""
        with self._lock:
            model, scale = self.model, self.scale
        xb = torch.from_numpy(scale.apply(np.asarray(x_logged, dtype=np.float32)))
        return ((model(xb) - xb) ** 2).mean(1).numpy()

    @torch.no_grad()
    def top_features(self, x_logged: np.ndarray, k: int = 5) -> list[dict]:
        """Which features reconstruct worst for one record: the explanation shown with an alert."""
        with self._lock:
            model, scale, names = self.model, self.scale, self.features
        xb = torch.from_numpy(scale.apply(np.asarray(x_logged, dtype=np.float32).reshape(1, -1)))
        fe = ((model(xb) - xb) ** 2)[0]
        order = fe.argsort(descending=True)[:k].tolist()
        return [{"feature": names[i], "error": float(fe[i]), "value": float(xb[0, i])} for i in order]


def timed_vote(times: np.ndarray, flags: np.ndarray, window_rows: int, seconds: float, min_rows: int) -> np.ndarray:
    """Causal vote over the rows of the last `seconds`, at most `window_rows` of them: alert when more than half are flagged
    and at least `min_rows` rows are in view. Unlike a pure row count this forgets an attack after `seconds` even on a
    device that sends a packet every few seconds, and a single odd row on a quiet device cannot raise an alert."""
    n = len(flags)
    if n == 0:
        return np.zeros(0, dtype=bool)
    cs = np.concatenate([[0], np.cumsum(flags.astype(np.int64))])
    idx = np.arange(n)
    start = np.maximum(idx - window_rows + 1, np.searchsorted(times, times - seconds, side="right"))
    count = idx - start + 1
    return ((cs[idx + 1] - cs[start]) * 2 > count) & (count >= min_rows)


class TimedVote:
    """Streaming form of `timed_vote`: push (time, flag) pairs in order."""

    def __init__(self, window_rows: int, seconds: float, min_rows: int) -> None:
        self.window_rows, self.seconds, self.min_rows = max(1, window_rows), seconds, max(1, min_rows)
        self.buf: deque = deque()
        self.count = 0

    def push(self, t: float, flag: bool) -> bool:
        self.buf.append((t, flag)); self.count += flag
        while len(self.buf) > self.window_rows or self.buf[0][0] <= t - self.seconds:
            self.count -= self.buf.popleft()[1]
        return self.count * 2 > len(self.buf) and len(self.buf) >= self.min_rows

    def push_many(self, times: np.ndarray, flags: np.ndarray) -> np.ndarray:
        return np.fromiter((self.push(float(t), bool(f)) for t, f in zip(times, flags)), dtype=bool, count=len(flags))


class StreamVote:
    """Causal majority vote over the last `window` raw flags of one stream (same rule as bcfl_ae.detect.causal_vote)."""

    def __init__(self, window: int) -> None:
        self.window = max(1, window)
        self.buf: deque[bool] = deque(maxlen=self.window)
        self.count = 0

    def push(self, flag: bool) -> bool:
        if len(self.buf) == self.buf.maxlen:
            self.count -= self.buf[0]
        self.buf.append(flag)
        self.count += flag
        return self.count * 2 > len(self.buf)

    def push_many(self, flags: np.ndarray) -> np.ndarray:
        return np.fromiter((self.push(bool(f)) for f in flags), dtype=bool, count=len(flags))


class RowVote(StreamVote):
    """StreamVote with the same push_many(times, flags) signature as TimedVote (times are ignored)."""

    def push_many(self, times: np.ndarray, flags: np.ndarray) -> np.ndarray:  # type: ignore[override]
        return super().push_many(flags)


def make_vote(bundle: "ModelBundle"):
    """Row-count vote for the dataset model (its rows have no clock); time-aware vote when the model's meta asks for it."""
    p = bundle.meta.get("params", {}) if isinstance(bundle.meta, dict) else {}
    if p.get("vote_seconds"):
        return TimedVote(bundle.window, float(p["vote_seconds"]), int(p.get("min_rows", 1)))
    return RowVote(bundle.window)
