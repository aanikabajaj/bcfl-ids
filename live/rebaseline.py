"""The parts of the operator-confirmed re-baseline (docs/DRIFT_ADAPTATION.md) that can be tested on their own, and the run profiles.

Used by live/lab_run.py. Nothing here runs unless the matching flag or profile is given.
"""
from __future__ import annotations

import numpy as np


def operator_labels(y: np.ndarray, miss: float, seed: int, device: int, t: float) -> np.ndarray:
    """The labels a fallible operator confirms (experiments). Each 60 s stretch of attack traffic is confirmed as normal with probability
    `miss`, decided once per device and stretch, so a whole attack window is usually missed, not single rows. `y` is not changed."""
    if miss <= 0.0:
        return y
    u = np.random.default_rng([int(seed), int(device), int(t // 60.0), 977]).random()
    return np.where(y > 0, 0, y) if u < miss else y


def transient_novel_keep(times: np.ndarray, keys: np.ndarray, known: np.ndarray, persist: float, bucket_s: float = 60.0, burst: float = 0.0) -> np.ndarray:
    """Endpoint-novelty check on confirmed rows: True for rows to keep.

    A remote endpoint outside `known` is novel. A new normal service keeps talking to its server, so its endpoint shows up in most time
    buckets of the window; an attack window (a flood, a scan, junk) shows up in a few buckets, or each endpoint only once. Rows of novel
    endpoints present in fewer than `persist` of the window's buckets are dropped.

    With `burst` > 0 they are dropped only in buckets that hold more than `burst` times as many of them as the median bucket. Traffic that
    steadily reaches new endpoints (browsing, CDNs) gives every bucket a similar number and is kept; with no such traffic the median is
    zero and every such row is dropped, as without `burst`.
    """
    times, keys = np.asarray(times, dtype=np.float64), np.asarray(keys, dtype=np.int64)
    bucket = (times // bucket_s).astype(np.int64)
    n_buckets = max(1, len(np.unique(bucket)))
    novel = ~np.isin(keys, known)
    if not novel.any():
        return np.ones(len(keys), dtype=bool)
    pairs = np.unique(np.stack([keys[novel], bucket[novel]], axis=1), axis=0)
    endpoint, buckets_seen = np.unique(pairs[:, 0], return_counts=True)
    transient = endpoint[buckets_seen < persist * n_buckets]
    drop = novel & np.isin(keys, transient)
    if burst > 0.0 and drop.any():
        buckets = np.unique(bucket)
        counts = np.array([int(drop[bucket == b].sum()) for b in buckets])
        drop &= np.isin(bucket, buckets[counts > burst * np.median(counts)])
    return ~drop


def crossfit_errors(w0, x, cfg, seed: int, folds: int = 5) -> np.ndarray:
    """Out-of-sample reconstruction errors from a blocked cross-fit. `x` (scaled rows, torch tensor, in time order) is cut into `folds`
    consecutive blocks; each block is scored by a model trained from `w0` on the other blocks. Errors are returned in row order."""
    import torch

    from bcfl_ae.federated import local_train
    from bcfl_ae.model import Autoencoder, row_errors
    from bcfl_ids.model import load_flat

    parts = np.array_split(np.arange(len(x)), folds)
    out = []
    for j, hold in enumerate(parts):
        keep = np.concatenate([p for i, p in enumerate(parts) if i != j])
        w = w0 + local_train(Autoencoder(), w0, x[keep], cfg, torch.Generator().manual_seed(seed + 100 * (j + 1)))
        model = Autoencoder()
        load_flat(model, w.clone())
        model.eval()
        out.append(row_errors(model, x[hold].numpy()))
    return np.concatenate(out)


def threshold_from_errors(errors: np.ndarray, q: float = 0.99, margin: float = 1.0, q_lo: float | None = None, tail_ratio: float = 3.0) -> float:
    """New threshold from held-out errors. With `q_lo` (per-device quantile): use the q_lo quantile, unless the device's error tail is heavy
    (the q quantile is more than `tail_ratio` times the q_lo one: bursty normal traffic), then the q quantile."""
    hi = float(np.quantile(errors, q))
    if q_lo is None:
        return hi * margin
    lo = float(np.quantile(errors, q_lo))
    return (hi if hi > tail_ratio * lo else lo) * margin


def apply_profile(a) -> None:
    """Fill in the settings of `a.profile` on an argparse namespace. Values given explicitly on the command line win."""
    if a.profile == "hardened":
        # docs/GATE_FIX.md: comparable update sizes, own-device trusted-data check, rank check, drift gate.
        a.update_rows = a.update_rows or 1500
        a.anchor_rows = a.anchor_rows or 300
        a.anchor_own = True
        a.rank_min = a.rank_min if a.rank_min is not None else 0.3
        a.anchor_primary = True
        a.drift_min = a.drift_min or 0.05
    elif a.profile == "drift-repair":
        # docs/DRIFT_ADAPTATION.md: operator-confirmed local re-baseline, cross-fit threshold per device, endpoint check on confirmed rows.
        # The operator's action itself cannot be defaulted: --operator-confirm-after says when it happens.
        if not a.operator_confirm_after:
            raise SystemExit("--profile drift-repair needs --operator-confirm-after (when the operator confirms the new behaviour)")
        a.rebaseline = a.rebaseline or "local"
        if a.rebaseline != "local":
            raise SystemExit("--profile drift-repair is a local re-baseline; do not combine it with --rebaseline federated")
        a.rebaseline_crossfit = True
        a.rebaseline_adaptive = True
        a.rebaseline_confirmed_only = True if a.rebaseline_confirmed_only is None else a.rebaseline_confirmed_only
        a.rebaseline_novel_persist = 0.2 if a.rebaseline_novel_persist is None else a.rebaseline_novel_persist
        a.min_rows = 100 if a.min_rows is None else a.min_rows
        a.rebaseline_novel_burst = 2.0 if a.rebaseline_novel_burst is None else a.rebaseline_novel_burst
