"""Shared bin edges for the binned detector, from each client's own quantiles; raw records never leave a client."""
from __future__ import annotations

import numpy as np


def client_edges(x: np.ndarray, bins: int) -> np.ndarray:
    """What one client contributes: the quantiles of each of its scaled features, shape (features, bins + 1)."""
    return np.quantile(x, np.linspace(0, 1, bins + 1), axis=0).T


def edges_bytes(edges: np.ndarray) -> bytes:
    """As stored and hashed: row by row, feature after feature."""
    return np.ascontiguousarray(edges, dtype=np.float64).tobytes()


def edges_from_bytes(data: bytes, bins: int) -> np.ndarray:
    return np.frombuffer(data, dtype=np.float64).reshape(-1, bins + 1).copy()


def shared_edges(edges: list[np.ndarray]) -> np.ndarray:
    """The median over clients, so a minority of liars cannot move an edge outside the honest range."""
    return np.median(np.stack(edges), axis=0).astype(np.float32)
