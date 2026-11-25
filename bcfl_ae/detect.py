"""Threshold agreement, smoothing and evaluation for the autoencoder detector.

Threshold: each client reports error statistics measured on its own benign validation rows. The server
combines them with a trimmed vote (or a plain mean for defences without the robust scale), so one liar
cannot set the threshold. Smoothing: a causal majority vote over the last `window` records of one stream.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

from bcfl_ids.config import BENIGN, CLASSES, DEVICE_IDS, NUM_CLASSES, TARGET_FAMILY
from bcfl_ids.metrics import wilson
from bcfl_ids.scaler import Scale

from .data import AEClient
from .model import row_errors

QUANTILES = (0.95, 0.99, 0.995, 0.999)
FROZEN_FAMILIES = ("gafgyt_tcp", "gafgyt_udp")


@dataclass
class DetectParams:
    method: str = "quantile"  # quantile (trimmed vote of the sites' quantiles) | meanstd | pooled (quantile of all sites' errors together)
    q: float = 0.99           # benign-error quantile used as the threshold
    k: float = 3.0            # for meanstd: mean + k * std
    window: int = 20          # majority vote over this many consecutive records
    trim_sites: int = 0       # for pooled: drop this many sites from each end (by their own 99th percentile) before pooling; 0 = use all sites


HIST_EDGES = np.geomspace(1e-6, 1e4, 1001)   # 1000 log-spaced bins, about 2.3% apart: enough to pool quantiles across sites


def client_error_stats(model, scale: Scale, x_val_benign: np.ndarray) -> dict:
    e = row_errors(model, scale.apply(x_val_benign))
    hist = np.histogram(np.clip(e, HIST_EDGES[0], HIST_EDGES[-1] * 0.999999), bins=HIST_EDGES)[0]
    # `hist` lets the coordinator compute the pooled quantile of all sites' errors without seeing any row (see pooled_quantile).
    return {"mean": float(e.mean()), "std": float(e.std()), "q": {str(q): float(np.quantile(e, q)) for q in QUANTILES}, "n": len(e), "hist": hist.tolist()}


def pooled_quantile(stats: list[dict], q: float, trim_sites: int = 0) -> float:
    """The q-quantile of all sites' held-back normal errors taken together, from their histograms (log-interpolated inside a bin).
    With `trim_sites` > 0 the sites with the lowest and the highest own 99th percentile are left out first (at most while 3 remain),
    so a site that reports a doctored histogram cannot move the pooled threshold by itself."""
    if any("hist" not in s for s in stats):
        raise ValueError("every site must report an error histogram for the pooled threshold rule")
    t = min(int(trim_sites), (len(stats) - 1) // 2)
    if t > 0:
        stats = sorted(stats, key=lambda s: s["q"]["0.99"])[t : len(stats) - t]
    h = np.sum([np.asarray(s["hist"], dtype=np.float64) for s in stats], axis=0)
    total = h.sum()
    if total <= 0:
        raise ValueError("no held-back rows reported")
    cum = np.cumsum(h)
    i = int(np.searchsorted(cum, q * total))
    i = min(i, len(h) - 1)
    below = cum[i - 1] if i else 0.0
    frac = (q * total - below) / max(h[i], 1e-12)
    lo, hi = np.log(HIST_EDGES[i]), np.log(HIST_EDGES[i + 1])
    return float(np.exp(lo + min(max(frac, 0.0), 1.0) * (hi - lo)))


def _vote(values: list[float], trim: int | None) -> float:
    v = np.sort(np.asarray(values, dtype=np.float64))
    if trim:
        t = min(trim, (len(v) - 1) // 2)
        v = v[t : len(v) - t]
    return float(v.mean())


def agree_threshold(stats: list[dict], p: DetectParams, trim: int | None) -> float:
    if p.method == "meanstd":
        return _vote([s["mean"] for s in stats], trim) + p.k * _vote([s["std"] for s in stats], trim)
    if p.method == "pooled":
        return pooled_quantile(stats, p.q, p.trim_sites)
    return _vote([s["q"][str(p.q)] for s in stats], trim)


def causal_vote(flags: np.ndarray, window: int) -> np.ndarray:
    """flag[i] = more than half of the last `window` raw flags are set (shorter at the start of a stream)."""
    if window <= 1 or len(flags) == 0:
        return flags.astype(bool)
    f = flags.astype(np.int64)
    c = np.cumsum(f)
    lag = np.zeros_like(c)
    if len(c) > window:
        lag[window:] = c[:-window]
    n = np.minimum(np.arange(1, len(f) + 1), window)
    return (c - lag) * 2 > n


def _runs(y: np.ndarray) -> list[tuple[int, int]]:
    cuts = np.flatnonzero(np.diff(y) != 0) + 1
    starts = np.concatenate([[0], cuts])
    ends = np.concatenate([cuts, [len(y)]])
    return list(zip(starts.tolist(), ends.tolist()))


def _binary(tp: int, fn: int, fp: int, tn: int) -> dict:
    denom = math.sqrt(float(tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    return {
        "detection_rate": rec if tp + fn else None,
        "false_positive_rate": fp / (tn + fp) if tn + fp else None,
        "precision": prec,
        "f1": 2 * prec * rec / (prec + rec) if prec + rec else 0.0,
        "mcc": (tp * tn - fp * fn) / denom if denom else 0.0,
        "tp": tp, "fn": fn, "fp": fp, "tn": tn,
    }


@torch.no_grad()
def evaluate(model, scale: Scale, threshold: float, clients: list[AEClient], p: DetectParams, split: str = "test", frac: float = 1.0, attackers: list[int] | None = None, auc: bool = True) -> dict:
    """Score every record of `split`. Each stream (one source file) is scored in order, and only its first
    `frac` is used when frac < 1, so smoothing stays valid. Headline numbers use honest devices only."""
    attackers = set(attackers or [])
    raw = np.zeros((len(DEVICE_IDS), NUM_CLASSES, 2), dtype=np.int64)     # [device, class, not flagged / flagged]
    smooth = np.zeros_like(raw)
    score_parts, label_parts = [], []
    for i, c in enumerate(clients):
        x, y = c.split(split)
        y = np.asarray(y)
        for s, e in _runs(y):
            m = max(1, int(math.ceil((e - s) * frac)))
            errs = row_errors(model, scale.apply(np.asarray(x[s : s + m])))
            flags = errs > threshold
            sm = causal_vote(flags, p.window)
            cls = int(y[s])
            raw[i, cls, 1] += int(flags.sum()); raw[i, cls, 0] += int((~flags).sum())
            smooth[i, cls, 1] += int(sm.sum()); smooth[i, cls, 0] += int((~sm).sum())
            if auc and c.device not in attackers:
                score_parts.append(errs); label_parts.append(np.full(m, cls != BENIGN))
    honest = [i for i, d in enumerate(DEVICE_IDS) if d not in attackers]

    def summarise(cube: np.ndarray) -> dict:
        h = cube[honest].sum(0)
        tp, fn = int(h[1:, 1].sum()), int(h[1:, 0].sum())
        fp, tn = int(h[BENIGN, 1]), int(h[BENIGN, 0])
        out = _binary(tp, fn, fp, tn)
        out["per_family_detection"] = {CLASSES[k]: float(h[k, 1] / h[k].sum()) for k in range(1, NUM_CLASSES) if h[k].sum()}
        out["target_family_evasion"] = float(h[TARGET_FAMILY, 0] / h[TARGET_FAMILY].sum()) if h[TARGET_FAMILY].sum() else None
        # About 99.9% of gafgyt_tcp and gafgyt_udp rows are one frozen feature vector per device, so a model's
        # verdict on those two families rests on a single point. Report detection without them as well.
        live = [k for k in range(1, NUM_CLASSES) if CLASSES[k] not in FROZEN_FAMILIES]
        tp2, fn2 = int(h[live, 1].sum()), int(h[live, 0].sum())
        out["detection_rate_excl_frozen"] = tp2 / (tp2 + fn2) if tp2 + fn2 else None
        devices = {}
        for j, d in enumerate(DEVICE_IDS):
            dc = cube[j]
            b = _binary(int(dc[1:, 1].sum()), int(dc[1:, 0].sum()), int(dc[BENIGN, 1]), int(dc[BENIGN, 0]))
            devices[str(d)] = {"detection_rate": b["detection_rate"], "false_positive_rate": b["false_positive_rate"],
                               "benign_rows": b["fp"] + b["tn"], "fpr_ci": wilson(b["fp"], b["fp"] + b["tn"]), "malicious": d in attackers}
        out["devices"] = devices
        fprs = [v["false_positive_rate"] for v in devices.values() if not v["malicious"] and v["false_positive_rate"] is not None]
        out["worst_device_fpr"] = max(fprs) if fprs else None
        return out

    result = {"raw": summarise(raw), "smoothed": summarise(smooth), "threshold": float(threshold), "window": p.window, "split": split}
    if auc and score_parts:
        yy = np.concatenate(label_parts)
        result["auc"] = float(roc_auc_score(yy, np.concatenate(score_parts))) if 0 < yy.sum() < len(yy) else None
    return result
