"""Federated feature scaling from aggregate statistics only; raw records never leave a client."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class ClientStats:
    n: float
    s: np.ndarray  # per-feature sum
    q: np.ndarray  # per-feature sum of squares


@dataclass
class Scale:
    mean: np.ndarray
    std: np.ndarray

    def apply(self, x: np.ndarray) -> np.ndarray:
        return np.clip((x - self.mean) / self.std, -10.0, 10.0).astype(np.float32)


def client_stats(x: np.ndarray, chunk: int = 200_000) -> ClientStats:
    s = np.zeros(x.shape[1], dtype=np.float64)
    q = np.zeros(x.shape[1], dtype=np.float64)
    for i in range(0, len(x), chunk):
        b = np.asarray(x[i : i + chunk], dtype=np.float64)
        s += b.sum(0)
        q += (b * b).sum(0)
    return ClientStats(float(len(x)), s, q)


def stats_bytes(c: ClientStats) -> bytes:
    """What a client contributed, as stored and hashed: row count, per-feature sums, per-feature sums of squares."""
    return np.concatenate([[c.n], c.s, c.q]).astype(np.float64).tobytes()


def stats_from_bytes(data: bytes) -> ClientStats:
    values = np.frombuffer(data, dtype=np.float64)
    d = (len(values) - 1) // 2
    return ClientStats(float(values[0]), values[1 : 1 + d].copy(), values[1 + d :].copy())


def scale_bytes(scale: Scale) -> bytes:
    return np.concatenate([scale.mean, scale.std]).astype(np.float64).tobytes()


def scale_from_bytes(data: bytes) -> Scale:
    mean, std = np.split(np.frombuffer(data, dtype=np.float64).copy(), 2)
    return Scale(mean, std)


def _safe_std(var: np.ndarray) -> np.ndarray:
    std = np.sqrt(np.maximum(var, 0.0))
    std[std < 1e-8] = 1.0  # constant features are left unscaled
    return std


def _with_rows(stats: list[ClientStats]) -> list[ClientStats]:
    """A client with no training rows has nothing to report (its mean would be 0/0). Leave it out; if nobody has rows there is no scale."""
    live = [c for c in stats if c.n > 0]
    if not live:
        raise ValueError("no client has any training rows, so no feature scale can be fitted")
    return live


def aggregate_pooled(stats: list[ClientStats]) -> Scale:
    """Exactly what a StandardScaler on pooled data would fit, but one lying client can break it."""
    stats = _with_rows(stats)
    n = sum(c.n for c in stats)
    mean = sum(c.s for c in stats) / n
    var = sum(c.q for c in stats) / n - mean**2
    return Scale(mean, _safe_std(var))


def _trimmed(values: np.ndarray, trim: int) -> np.ndarray:
    """Coordinate-wise trimmed mean over clients (axis 0)."""
    trim = min(trim, (len(values) - 1) // 2)     # with few clients, trim less rather than trim everything away (an empty mean is NaN)
    ordered = np.sort(values, axis=0)
    return ordered[trim : len(values) - trim].mean(axis=0)


def aggregate_robust(stats: list[ClientStats], trim: int = 3) -> Scale:
    """Each client gets one vote per feature, so up to `trim` liars cannot leave the honest range."""
    stats = _with_rows(stats)
    means = np.stack([c.s / c.n for c in stats])
    second = np.stack([c.q / c.n for c in stats])
    mean = _trimmed(means, trim)
    var = _trimmed(second, trim) - mean**2
    return Scale(mean, _safe_std(var))


def poison_stats(c: ClientStats, factor: float = 1e4) -> ClientStats:
    """What a lying client reports: inflated sums, so the shared mean and deviation are corrupted."""
    return ClientStats(c.n, c.s * factor, c.q * factor * factor)
