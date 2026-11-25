"""Streaming engine: replays recorded traffic at a chosen rate through the scorer and emits live events.

Honest scope: the rows are recorded N-BaIoT feature vectors, paced by a clock. What is live is the pipeline
(rate-controlled arrival, scoring, smoothing, alerting, latency measurement). The packet-level front end is
live/extractor.py, which feeds the same scorer.
"""
from __future__ import annotations

import asyncio
import json
import time
from collections import deque
from pathlib import Path

import numpy as np

from bcfl_ids.config import CLASSES, DEVICES

from .scoring import AE_DIR, Scorer, StreamVote

TICK = 0.1  # seconds between batches

SCENARIOS: dict[str, list[tuple[str, float]]] = {
    "syn_flood": [("benign", 20), ("mirai_syn", 20), ("benign", 20)],
    "scan_then_flood": [("benign", 15), ("mirai_scan", 15), ("benign", 10), ("mirai_udp", 15), ("benign", 15)],
    "gafgyt_combo": [("benign", 20), ("gafgyt_combo", 20), ("benign", 20)],
    "all_families": [("benign", 12)] + [x for f in CLASSES[1:] for x in ((f, 8), ("benign", 5))],
    "benign_only": [("benign", 60)],
}


class ReplaySource:
    """Contiguous recorded stretches per device and family. Wraps around when a stretch is used up."""

    def __init__(self, path: Path = AE_DIR / "replay.npz") -> None:
        z = np.load(path)
        self.devices = [int(d) for d in z["devices"]]
        self.data: dict[tuple[int, int], np.ndarray] = {}
        for key in z.files:
            if key.startswith("x_"):
                _, d, c = key.split("_")
                self.data[(int(d), int(c))] = z[key]
        self.pos: dict[tuple[int, int], int] = {}

    def families(self, device: int) -> list[str]:
        return [CLASSES[c] for (d, c) in self.data if d == device]

    def take(self, device: int, family: str, n: int) -> np.ndarray | None:
        key = (device, CLASSES.index(family))
        arr = self.data.get(key)
        if arr is None:
            return None
        p = self.pos.get(key, 0)
        idx = (np.arange(p, p + n)) % len(arr)
        self.pos[key] = (p + n) % len(arr)
        return arr[idx]


class Engine:
    def __init__(self, scorer: Scorer, source: ReplaySource) -> None:
        self.scorer, self.source = scorer, source
        self.running = False
        self.task: asyncio.Task | None = None
        self.listeners: set = set()
        self.rate = 200           # rows per second, per device
        self.devices = list(source.devices)
        self.scenario = "syn_flood"
        self.loop_scenario = True
        self._reset()

    def _reset(self) -> None:
        self.elapsed = 0.0
        self.counters = {"rows": 0, "tp": 0, "fn": 0, "fp": 0, "tn": 0, "alerts": 0}
        self.by_family: dict[str, list[int]] = {}
        self.lat = deque(maxlen=600)
        self.delays: list[dict] = []
        self.votes: dict[int, StreamVote] = {}
        self.in_alert: dict[int, bool] = {}
        self.seg_state: dict[int, dict] = {}
        self.rows_per_s = 0.0

    # ---- control -------------------------------------------------------------------------------------------
    def configure(self, rate: int | None = None, devices: list[int] | None = None, scenario: str | None = None, loop: bool | None = None) -> None:
        if rate is not None:
            self.rate = int(min(max(rate, 1), 5000))
        if devices:
            self.devices = [d for d in devices if d in self.source.devices] or self.devices
        if scenario:
            if scenario not in SCENARIOS:
                raise ValueError(f"unknown scenario {scenario}")
            self.scenario = scenario
        if loop is not None:
            self.loop_scenario = bool(loop)

    def start(self) -> None:
        if self.running:
            return
        self._reset()
        self.task = asyncio.get_running_loop().create_task(self._run())
        self.running = True

    async def stop(self) -> None:
        self.running = False
        if self.task:
            await self.task
            self.task = None

    def status(self) -> dict:
        lat = np.asarray(self.lat) if self.lat else np.zeros(1)
        return {
            "running": self.running, "rate": self.rate, "devices": self.devices, "scenario": self.scenario, "loop": self.loop_scenario,
            "elapsed": round(self.elapsed, 2), "counters": self.counters, "model_version": self.scorer.version, "threshold": self.scorer.threshold,
            "latency_ms": {"p50": float(np.percentile(lat, 50)), "p95": float(np.percentile(lat, 95)), "p99": float(np.percentile(lat, 99))},
            "rows_per_s": round(self.rows_per_s, 1), "delays": self.delays[-20:], "by_family": {k: {"flagged": v[0], "total": v[1]} for k, v in self.by_family.items()},
        }

    # ---- plumbing ------------------------------------------------------------------------------------------
    async def _emit(self, msg: dict) -> None:
        text = json.dumps(msg, default=float)
        for ws in list(self.listeners):
            try:
                await ws.send_text(text)
            except Exception:
                self.listeners.discard(ws)

    def _segment(self, t: float) -> tuple[str, float, int] | None:
        plan = SCENARIOS[self.scenario]
        total = sum(s for _, s in plan)
        if t >= total and not self.loop_scenario:
            return None
        t = t % total
        acc = 0.0
        for i, (family, seconds) in enumerate(plan):
            if t < acc + seconds:
                return family, acc + seconds - t, i
            acc += seconds
        return plan[-1][0], 0.0, len(plan) - 1

    # ---- the loop ------------------------------------------------------------------------------------------
    async def _run(self) -> None:
        await self._emit({"type": "state", "running": True, "scenario": self.scenario})
        started = time.perf_counter()
        n_rate_rows = 0
        try:
            while self.running:
                tick_start = time.perf_counter()
                seg = self._segment(self.elapsed)
                if seg is None:
                    break
                family, remaining, seg_index = seg
                n = max(1, int(round(self.rate * TICK)))
                parts, owners = [], []
                for d in self.devices:
                    rows = self.source.take(d, family, n)
                    if rows is None:  # this device has no recorded traffic of that family: keep it benign
                        rows, fam = self.source.take(d, "benign", n), "benign"
                    else:
                        fam = family
                    parts.append(rows); owners.append((d, fam))
                x = np.concatenate(parts)
                errs = self.scorer.errors(x)
                thr = self.scorer.threshold
                flags = errs > thr
                series, new_alerts = [], []
                for i, (d, fam) in enumerate(owners):
                    sl = slice(i * n, (i + 1) * n)
                    vote = self.votes.setdefault(d, StreamVote(self.scorer.window))
                    if vote.window != self.scorer.window:
                        vote = self.votes[d] = StreamVote(self.scorer.window)
                    sm = vote.push_many(flags[sl])
                    is_attack = fam != "benign"
                    tp = int(sm.sum()) if is_attack else 0
                    fp = int(sm.sum()) if not is_attack else 0
                    c = self.counters
                    c["rows"] += n; c["tp"] += tp; c["fn"] += (n - tp) if is_attack else 0; c["fp"] += fp; c["tn"] += (n - fp) if not is_attack else 0
                    fam_row = self.by_family.setdefault(fam, [0, 0]); fam_row[0] += int(sm.sum()); fam_row[1] += n
                    st = self.seg_state.get(d)
                    key = (self.scenario, seg_index, int(self.elapsed // sum(s for _, s in SCENARIOS[self.scenario])))
                    if is_attack:
                        if st is None or st["key"] != key:
                            st = self.seg_state[d] = {"key": key, "family": fam, "seen": 0, "done": False}
                        if not st["done"]:
                            hit = np.flatnonzero(sm)
                            if len(hit):
                                st["done"] = True
                                delay = (st["seen"] + int(hit[0])) / max(1, self.rate)
                                rec = {"device": d, "family": fam, "seconds": round(delay, 3)}
                                self.delays.append(rec); new_alerts.append({"type": "delay", **rec})
                            st["seen"] += n
                    else:
                        self.seg_state.pop(d, None)
                    onset = bool(sm.any()) and not self.in_alert.get(d, False)
                    self.in_alert[d] = bool(sm[-1])
                    if onset:
                        j = i * n + int(np.flatnonzero(sm)[0])
                        c["alerts"] += 1
                        new_alerts.append({"type": "alert", "device": d, "device_name": DEVICES[d][0], "true_family": fam, "error": float(errs[j]), "threshold": thr,
                                           "elapsed": round(self.elapsed, 2), "top_features": self.scorer.top_features(x[j])})
                    series.append({"device": d, "err_mean": float(errs[sl].mean()), "err_max": float(errs[sl].max()), "alert_frac": float(sm.mean()), "family": fam})
                e2e = (time.perf_counter() - tick_start) * 1000.0
                self.lat.append(e2e)
                self.elapsed += TICK
                n_rate_rows += n * len(self.devices)
                self.rows_per_s = n_rate_rows / max(1e-6, time.perf_counter() - started)
                await self._emit({"type": "tick", "elapsed": round(self.elapsed, 2), "segment": {"family": family, "remaining": round(remaining, 1)}, "series": series,
                                  "threshold": thr, "model_version": self.scorer.version, "counters": self.counters, "latency_ms": round(e2e, 3), "rows_per_s": round(self.rows_per_s, 1)})
                for a in new_alerts:
                    await self._emit(a)
                await asyncio.sleep(max(0.0, TICK - (time.perf_counter() - tick_start)))
        finally:
            self.running = False
            await self._emit({"type": "state", "running": False})
