"""Packet-level engine for the live page: lab traffic -> extractor -> autoencoder -> vote, with optional federated rounds.

Same WebSocket events as live.stream.Engine (tick, alert, delay, state) plus `round` events, so the existing page works
unchanged and the new panels only add to it. `speed` is stream seconds per wall second.
"""
from __future__ import annotations

import asyncio
import json
import shutil
import time
from collections import deque
from pathlib import Path

import numpy as np

from bcfl_ae.federated import ae_config
from bcfl_ids.config import ARTIFACTS_DIR, BENIGN, CLASSES, DEVICE_IDS

from . import lab
from .edge import EdgeAgent
from .federation import Coordinator, LiveFederation, ModelRegistry
from .poison import MODES, PoisonedAgent
from .safeguards import apply_safeguards
from .scoring import ModelBundle
from .sources import RecordedSource

TICK = 0.1
ATTACKER_ORDER = [8, 4, 5]   # which devices are compromised, in order, when the page asks for 1, 2 or 3 poisoned agents
AE_LAB = ARTIFACTS_DIR / "ae_lab"
REGISTRY_LIVE = ARTIFACTS_DIR / "registry_live"
SAFEGUARD_MODES = ("on", "forced", "off")   # forced: update checks on, drift gate off so rounds run anyway

# name -> (stream window in the 12000 s recordings, description). Each device has its own attack schedule inside the window.
LAB_SCENARIOS = {
    "lab_attacks": ((9600.0, 9840.0), "first 240 s of the test window: every device is attacked, at different moments"),
    "lab_quiet": ((5000.0, 5240.0), "240 s of normal traffic only"),
    "lab_stealth": ((10830.0, 11070.0), "low-rate attacks (3-8% of normal intensity)"),
}


class LabEngine:
    def __init__(self) -> None:
        self.running = False
        self.task: asyncio.Task | None = None
        self.listeners: set = set()
        self.devices = list(DEVICE_IDS)
        self.names = {d: lab.PROFILES[d] for d in DEVICE_IDS}
        self.scenario = "lab_attacks"
        self.speed = 5.0
        self.federate = False
        self.safeguards = "on"
        self.attack, self.n_attackers, self.compromised = "", 1, []
        self.round_seconds = 60.0
        self.rate = 0
        self.bundle: ModelBundle | None = None
        self._reset()

    def _reset(self) -> None:
        self.elapsed = 0.0
        self.counters = {"rows": 0, "tp": 0, "fn": 0, "fp": 0, "tn": 0, "alerts": 0}
        self.by_family: dict[str, list[int]] = {}
        self.lat: deque = deque(maxlen=600)
        self.delays: list[dict] = []
        self.rows_per_s = 0.0
        self.rounds: list[dict] = []
        self.prev_alert: dict[int, bool] = {}
        self.agents: dict[int, EdgeAgent] = {}
        self.version = 1
        self.threshold = 0.0
        self.window = 80

    def configure(self, rate=None, devices=None, scenario=None, loop=None, speed=None, federate=None, round_seconds=None, attack=None, n_attackers=None, safeguards=None) -> None:
        if safeguards is not None and not self.running:
            if safeguards not in SAFEGUARD_MODES:
                raise ValueError(f"unknown safeguard mode {safeguards}")
            self.safeguards = safeguards
        if attack is not None and not self.running:
            if attack not in ("",) + MODES:
                raise ValueError(f"unknown poisoning mode {attack}")
            self.attack = attack
        if n_attackers is not None and not self.running:
            self.n_attackers = int(min(max(n_attackers, 1), 3))
        if scenario:
            if scenario not in LAB_SCENARIOS:
                raise ValueError(f"unknown lab scenario {scenario}")
            self.scenario = scenario
        if speed is not None:
            self.speed = float(min(max(speed, 1.0), 40.0))
        if federate is not None and not self.running:
            self.federate = bool(federate)
        if round_seconds is not None:
            self.round_seconds = float(min(max(round_seconds, 10.0), 3600.0))

    @property
    def rounds_held(self) -> bool:
        """With safeguards on no round changes the model. The 'forced' and 'off' modes run rounds, to show what they do."""
        return self.federate and self.safeguards == "on"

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
        return {"running": self.running, "mode": "lab", "speed": self.speed, "federate": self.federate, "safeguards": self.safeguards, "rounds_held": self.rounds_held, "round_seconds": self.round_seconds, "devices": self.devices,
                "attack": self.attack, "compromised": self.compromised,
                "scenario": self.scenario, "loop": False, "elapsed": round(self.elapsed, 2), "counters": self.counters, "model_version": self.version, "threshold": self.threshold,
                "latency_ms": {"p50": float(np.percentile(lat, 50)), "p95": float(np.percentile(lat, 95)), "p99": float(np.percentile(lat, 99))},
                "rows_per_s": round(self.rows_per_s, 1), "delays": self.delays[-20:], "rounds": self.rounds[-10:],
                "by_family": {k: {"flagged": v[0], "total": v[1]} for k, v in self.by_family.items()}}

    async def _emit(self, msg: dict) -> None:
        text = json.dumps(msg, default=float)
        for ws in list(self.listeners):
            try:
                await ws.send_text(text)
            except Exception:
                self.listeners.discard(ws)

    def _build(self, window: tuple[float, float]) -> tuple[dict, LiveFederation | None]:
        self.bundle = ModelBundle.load(AE_LAB)
        bad = ATTACKER_ORDER[: self.n_attackers] if self.attack else []
        self.agents = {d: (PoisonedAgent(d, self.bundle, mode=self.attack, seed=0) if d in bad else EdgeAgent(d, self.bundle, seed=0)) for d in self.devices}
        self.compromised = bad
        self.version, self.threshold, self.window = 1, self.bundle.threshold, self.bundle.window
        sources = {d: RecordedSource(d, 0, 12000.0, window[0] - 60.0, window[1]) for d in self.devices}   # 60 s lead-in warms the feature windows
        fed = None
        if self.federate:
            if REGISTRY_LIVE.exists():
                shutil.rmtree(REGISTRY_LIVE)
            coord = Coordinator(self.bundle, ModelRegistry(REGISTRY_LIVE), ae_config(defence="proposed", rounds=1, seed=0, lr=1e-4, local_epochs=1))
            fed = LiveFederation(coord, self.agents, self.round_seconds, window[0] + self.round_seconds)
            if self.safeguards != "off":
                apply_safeguards(coord, self.agents, fed, seed=0, force_rounds=self.safeguards == "forced")
        return sources, fed

    async def _run(self) -> None:
        window, _ = LAB_SCENARIOS[self.scenario]
        await self._emit({"type": "state", "running": True, "scenario": self.scenario, "mode": "lab"})
        try:
            sources, fed = await asyncio.get_running_loop().run_in_executor(None, self._build, window)
            lo, hi = window
            for d in self.devices:                                  # lead-in: not shown, not counted
                pk, _ = sources[d].pop(lo)
                self.agents[d].process(pk)
            t = lo
            started = time.perf_counter()
            n_rows = 0
            last_err = {d: 0.0 for d in self.devices}
            done_seg: set = set()
            while self.running and t < hi:
                tick_start = time.perf_counter()
                step = TICK * self.speed
                t = min(hi, t + step)
                series, events, fam_now = [], [], "benign"
                for d in self.devices:
                    ag = self.agents[d]
                    pkts, y = sources[d].pop(t)
                    if not pkts:
                        series.append({"device": d, "err_mean": last_err[d], "err_max": last_err[d], "alert_frac": 0.0, "family": "benign"})
                        continue
                    res = ag.process(pkts)
                    errs, alert, times = res["error"], res["alert"], res["t"]
                    n_rows += len(pkts)
                    attack_rows = y > 0
                    if attack_rows.any():
                        fam_now = CLASSES[int(np.bincount(y[attack_rows]).argmax())]
                    for k in np.unique(y):
                        if k < 0:
                            continue
                        m = y == k
                        flagged = int(alert[m].sum())
                        row = self.by_family.setdefault(CLASSES[int(k)], [0, 0]); row[0] += flagged; row[1] += int(m.sum())
                        c = self.counters
                        c["rows"] += int(m.sum())
                        if k == BENIGN:
                            c["fp"] += flagged; c["tn"] += int(m.sum()) - flagged
                        else:
                            c["tp"] += flagged; c["fn"] += int(m.sum()) - flagged
                    prev = np.concatenate([[self.prev_alert.get(d, False)], alert[:-1]])
                    self.prev_alert[d] = bool(alert[-1])
                    onset = np.flatnonzero(alert & ~prev)
                    if len(onset):
                        j = int(onset[0])
                        self.counters["alerts"] += 1
                        events.append({"type": "alert", "device": d, "device_name": self.names[d], "true_family": CLASSES[int(y[j])] if y[j] >= 0 else "cooldown", "error": float(errs[j]),
                                       "threshold": ag.threshold, "elapsed": round(t - lo, 2), "top_features": self.agents[d].scorer.top_features(res["x"][j])})
                    for s in sources[d].segments:                   # detection delay: first alert row inside each attack window
                        key = (d, s.start)
                        if key in done_seg or not (s.start <= t):
                            continue
                        inside = (times >= s.start) & (times < s.end) & alert
                        if inside.any():
                            done_seg.add(key)
                            rec = {"device": d, "family": s.kind, "seconds": round(float(times[np.flatnonzero(inside)[0]] - s.start), 3)}
                            self.delays.append(rec); events.append({"type": "delay", **rec})
                    last_err[d] = float(errs.mean())
                    series.append({"device": d, "err_mean": float(errs.mean()), "err_max": float(errs.max()), "alert_frac": float(alert.mean()), "family": CLASSES[int(np.bincount(y[y >= 0]).argmax())] if (y >= 0).any() else "benign"})
                if fed and not self.rounds_held:
                    for ev in fed.poll(t):
                        if ev["type"] == "round":
                            self.rounds.append(ev)
                            self.version = next(iter(self.agents.values())).scorer.version
                            self.threshold = next(iter(self.agents.values())).scorer.threshold
                        events.append(ev)
                e2e = (time.perf_counter() - tick_start) * 1000.0
                self.lat.append(e2e)
                self.elapsed = t - lo
                self.rows_per_s = n_rows / max(1e-6, time.perf_counter() - started)
                await self._emit({"type": "tick", "elapsed": round(self.elapsed, 2), "segment": {"family": fam_now, "remaining": round(hi - t, 1)}, "series": series,
                                  "threshold": self.threshold, "model_version": self.version, "counters": self.counters, "latency_ms": round(e2e, 3), "rows_per_s": round(self.rows_per_s, 1)})
                for ev in events:
                    await self._emit(ev)
                await asyncio.sleep(max(0.0, TICK - (time.perf_counter() - tick_start)))
            if fed:
                await asyncio.get_running_loop().run_in_executor(None, fed.drain)
        finally:
            self.running = False
            await self._emit({"type": "state", "running": False, "mode": "lab"})
