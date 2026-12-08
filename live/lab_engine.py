"""Packet-level engine for the live page: lab traffic -> extractor -> autoencoder -> vote, with optional federated rounds.

Same WebSocket events as live.stream.Engine (tick, alert, delay, state) plus `round` events, so the existing page works
unchanged and the new panels only add to it. `speed` is stream seconds per wall second.

Two scenarios (OPEN_SCENARIOS) generate traffic until stopped: a lasting change that an operator can confirm, after which every device
re-trains locally (live.operator_demo), and a slow attacker. `extra_rules` adds the optional rules for quiet attackers.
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
from bcfl_ids import zk as zk_tools
from bcfl_ids.config import ARTIFACTS_DIR, BENIGN, CLASSES, DEVICE_IDS

from . import lab, operator_demo
from .edge import EdgeAgent
from .explain_alert import explain_alert
from .federation import Coordinator, LiveFederation, ModelRegistry
from .poison import MODES, PoisonedAgent
from .rebaseline import operator_labels
from .safeguards import apply_safeguards
from .scoring import ModelBundle
from .sources import STEADY, EndlessSource, RecordedSource

TICK = 0.1
ATTACKER_ORDER = [8, 4, 5]   # which devices are compromised, in order, when the page asks for 1, 2 or 3 poisoned agents
AE_LAB = ARTIFACTS_DIR / "ae_lab"
REGISTRY_LIVE = ARTIFACTS_DIR / "registry_live"
PROFILES = ARTIFACTS_DIR / "profiles_lab.json"   # each lab device's usual destinations, from its normal training traffic (experiments_ae.lab_profile)
NEW_DESTINATION_PACKETS = 3                      # packets to destinations outside the profile, within 5 s, that raise an alert (docs/LOW_RATE_ATTACKS.md)
PROOF_MODES = {"": None, "evidence": "off", "required": "proof"}   # page choice -> what the proofs may decide
SAFEGUARD_MODES = ("on", "forced", "off")   # forced: update checks on, drift gate off so rounds run anyway

# name -> (stream window in the 12000 s recordings, description). Each device has its own attack schedule inside the window.
LAB_SCENARIOS = {
    "lab_attacks": ((9600.0, 9840.0), "first 240 s of the test window: every device is attacked, at different moments"),
    "lab_quiet": ((5000.0, 5240.0), "240 s of normal traffic only"),
    "lab_stealth": ((10830.0, 11070.0), "low-rate attacks (3-8% of normal intensity)"),
}

# name -> description. Generated while they run, not recorded; they end when stopped.
OPEN_SCENARIOS = {
    "lab_change": "random attacks; you start a lasting change (a new cloud service) and confirm it",
    "lab_slow": "random attacks, and a slow quiet attacker on three devices",
}
RECENT_SECONDS = 300.0       # the "recent" figures cover this much stream time
MISTAKE_SHARE = 0.3          # attack stretches a mistaken operator confirms as normal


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
        self.extra_rules = False
        self.new_destinations = False        # alert on destinations a device never used in normal traffic
        self.mistakes = False
        self.verify = False                  # signed updates and a re-check of the rounds (live/audit.py)
        self.zk = ""                         # zero-knowledge proofs of each update (PROOF_MODES); they need the signed, re-checked rounds
        self.zk_prover = "snarkjs"           # "native": rapidsnark in a container, faster (needs Docker)
        self.verify_result: dict | None = None
        self.verifying: dict | None = None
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
        self.now = 0.0                       # stream time
        self.change_at: float | None = None
        self.confirm_at: float | None = None
        self.retrain: dict | None = None     # result of the re-baseline, once done
        self.retraining = False
        self._want_change = self._want_confirm = False
        self.recent: deque = deque()         # (stream time, tp, attack rows, fp, normal rows)
        self.slow = [0, 0]                   # slow attacker's rows: alerted, total

    def configure(self, rate=None, devices=None, scenario=None, loop=None, speed=None, federate=None, round_seconds=None, attack=None, n_attackers=None, safeguards=None, extra_rules=None, verify=None, zk=None, zk_prover=None, new_destinations=None) -> None:
        if new_destinations is not None and not self.running:
            if new_destinations and not PROFILES.exists():
                raise ValueError("the devices' usual destinations are not recorded yet: run python -m experiments_ae.lab_profile")
            self.new_destinations = bool(new_destinations)
        if zk_prover is not None and not self.running:
            if zk_prover not in zk_tools.PROVERS:
                raise ValueError(f"unknown prover {zk_prover}")
            if zk_prover == "native" and (zk if zk is not None else self.zk) and not zk_tools.native_available():
                raise ValueError("the faster prover is not available: start Docker Desktop, or choose the standard prover")
            self.zk_prover = zk_prover
        if zk is not None and not self.running:
            if zk not in PROOF_MODES:
                raise ValueError(f"unknown proof mode {zk}")
            if zk and not zk_tools.available(zk_tools.ALIGN):
                raise ValueError("the zero-knowledge tools are not built (zk/scripts/build.ps1)")
            self.zk = zk
        if verify is not None and not self.running:
            self.verify = bool(verify)
        if extra_rules is not None and not self.running:
            self.extra_rules = bool(extra_rules)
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
            if scenario not in LAB_SCENARIOS and scenario not in OPEN_SCENARIOS:
                raise ValueError(f"unknown lab scenario {scenario}")
            self.scenario = scenario
        if speed is not None:
            self.speed = float(min(max(speed, 1.0), 40.0))
        if federate is not None and not self.running:
            self.federate = bool(federate)
        if round_seconds is not None:
            self.round_seconds = float(min(max(round_seconds, 10.0), 3600.0))

    def request_change(self) -> None:
        if not self.running or self.scenario != "lab_change":
            raise ValueError("start the lasting-change scenario first")
        if self.change_at is not None or self._want_change:
            raise ValueError("the change has already started")
        self._want_change = True

    def request_confirm(self, mistakes: bool = False) -> None:
        if not self.running or self.scenario != "lab_change":
            raise ValueError("start the lasting-change scenario first")
        if self.change_at is None:
            raise ValueError("simulate the change before confirming it")
        if self.confirm_at is not None or self._want_confirm:
            raise ValueError("already confirmed")
        self.mistakes, self._want_confirm = bool(mistakes), True

    def operator_state(self) -> dict:
        left = None
        if self.confirm_at is not None and self.retrain is None:
            left = max(0.0, round(self.confirm_at + operator_demo.COLLECT_SECONDS - self.now, 1))
        stage = ("done" if self.retrain is not None else "retraining" if self.retraining else "collecting" if self.confirm_at is not None
                 else "changed" if self.change_at is not None else "ready")
        return {"stage": stage, "seconds_left": left, "result": self.retrain, "mistakes": self.mistakes}

    def recent_rates(self) -> dict:
        tp, attack, fp, normal = (sum(r[i] for r in self.recent) for i in (1, 2, 3, 4))
        return {"seconds": RECENT_SECONDS, "tp": tp, "attack_rows": attack, "fp": fp, "benign_rows": normal}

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
        return {"running": self.running, "mode": "lab", "verify": self.verify, "zk": self.zk, "zk_prover": self.zk_prover, "verify_result": self.verify_result, "speed": self.speed, "federate": self.federate, "safeguards": self.safeguards, "rounds_held": self.rounds_held, "extra_rules": self.extra_rules, "new_destinations": self.new_destinations, "operator": self.operator_state(),
                "recent": self.recent_rates(), "slow": {"alerted": self.slow[0], "total": self.slow[1]}, "round_seconds": self.round_seconds, "devices": self.devices,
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

    def _build(self, window: tuple[float, float | None], lead: float) -> tuple[dict, LiveFederation | None]:
        self.bundle = ModelBundle.load(AE_LAB)
        bad = ATTACKER_ORDER[: self.n_attackers] if self.attack else []
        self.agents = {d: (PoisonedAgent(d, self.bundle, mode=self.attack, seed=0) if d in bad else EdgeAgent(d, self.bundle, seed=0)) for d in self.devices}
        self.compromised = bad
        self.version, self.threshold, self.window = 1, self.bundle.threshold, self.bundle.window
        open_ended = self.scenario in OPEN_SCENARIOS
        if open_ended:
            slow = self.scenario == "lab_slow"
            sources = {d: EndlessSource(d, 1, steady=operator_demo.SLOW_PER_MINUTE if slow and d in operator_demo.SLOW_DEVICES else 0.0,
                                        steady_from=window[0] + 30.0) for d in self.devices}
        else:
            sources = {d: RecordedSource(d, 0, 12000.0, window[0] - lead, window[1]) for d in self.devices}   # the lead-in warms the feature windows
        for ag in self.agents.values():
            if self.extra_rules:
                operator_demo.add_extra_rules(ag)
            if self.scenario == "lab_change":      # the re-baseline needs each row's time and endpoint, and what was normal before the change
                ag.track_endpoints, ag.known_seconds = True, window[0]
        if self.new_destinations:
            known = json.loads(PROFILES.read_text())
            for d, ag in self.agents.items():
                ag.novelty_k, ag.learn_seconds = NEW_DESTINATION_PACKETS, 0.0
                ag.profile.update(np.asarray(known[str(d)], dtype=np.int64))
        fed = None
        self.verify_result = self.verifying = None
        if self.federate and not open_ended:      # rounds would replace the devices' own re-trained models
            if REGISTRY_LIVE.exists():
                shutil.rmtree(REGISTRY_LIVE)
            coord = Coordinator(self.bundle, ModelRegistry(REGISTRY_LIVE), ae_config(defence="proposed", rounds=1, seed=0, lr=1e-4, local_epochs=1))
            fed = LiveFederation(coord, self.agents, self.round_seconds, window[0] + self.round_seconds)
            if self.safeguards != "off":
                apply_safeguards(coord, self.agents, fed, seed=0, force_rounds=self.safeguards == "forced")
            if self.verify or self.zk:
                from .audit import start_verifying

                proofs = {"mode": "align", "enforce": PROOF_MODES[self.zk], "prover": self.zk_prover} if self.zk else None
                self.verifying = start_verifying(coord, self.agents, REGISTRY_LIVE, ipfs=True, proofs=proofs)
        return sources, fed

    def _accept_destinations(self) -> None:
        """What the operator confirmed as normal includes where it went: without this the new service would be alerted on for ever."""
        for ag in self.agents.values():
            with ag.lock:
                keys = [key for t, key, _ in ag.train_meta if t >= self.confirm_at and key >= 0]
            ag.profile.update(np.asarray(keys, dtype=np.int64))

    def _operator_step(self, sources: dict, t: float) -> None:
        """Act on the page's buttons between two ticks."""
        if self._want_change:
            self._want_change, self.change_at = False, t
            for src in sources.values():
                src.change_now(t)
        if self._want_confirm:
            self._want_confirm, self.confirm_at = False, t
            for ag in self.agents.values():
                ag.confirm_from = t

    async def _run(self) -> None:
        lead = operator_demo.LEARN_SECONDS if self.extra_rules else 120.0 if self.scenario in OPEN_SCENARIOS else 60.0
        window = (lead, None) if self.scenario in OPEN_SCENARIOS else LAB_SCENARIOS[self.scenario][0]
        await self._emit({"type": "state", "running": True, "scenario": self.scenario, "mode": "lab"})
        fed = None
        try:
            if lead > 120.0:
                await self._emit({"type": "notice", "text": f"Preparing: the extra rules first learn from {lead / 60:.0f} minutes of traffic."})
            sources, fed = await asyncio.get_running_loop().run_in_executor(None, self._build, window, lead)
            lo, hi = window

            def lead_in() -> None:                                  # not shown, not counted
                for until in np.arange(lo - lead + 30.0, lo + 1.0, 30.0):
                    for d in self.devices:
                        pk, _ = sources[d].pop(float(min(until, lo)))
                        self.agents[d].process(pk)

            await asyncio.get_running_loop().run_in_executor(None, lead_in)
            await self._emit({"type": "notice", "text": ""})
            base_threshold = self.threshold
            t = lo
            started = time.perf_counter()
            n_rows = 0
            last_err = {d: 0.0 for d in self.devices}
            done_seg: set = set()
            proving = None                       # the round whose proofs the page has been told about
            while self.running and (hi is None or t < hi):
                if self.confirm_at is not None and self.retrain is None and t >= self.confirm_at + operator_demo.COLLECT_SECONDS:
                    self.retraining = True
                    await self._emit({"type": "operator", **self.operator_state()})
                    if self.new_destinations:
                        self._accept_destinations()
                    self.retrain = await asyncio.get_running_loop().run_in_executor(None, operator_demo.rebaseline, self.agents, self.confirm_at)
                    self.retraining = False
                    self.version = max(ag.scorer.version for ag in self.agents.values())
                    await self._emit({"type": "operator", **self.operator_state()})
                self._operator_step(sources, t)
                tick_start = time.perf_counter()
                step = TICK * self.speed
                t = t + step if hi is None else min(hi, t + step)
                self.now = t
                tally = [0, 0, 0, 0]                # tp, attack rows, fp, normal rows of this tick
                series, events, fam_now = [], [], "benign"
                for d in self.devices:
                    ag = self.agents[d]
                    pkts, y = sources[d].pop(t)
                    if pkts and self.confirm_at is not None and self.retrain is None:
                        # the simulated operator: confirms what the lab knows to be normal (the slow attacker goes unnoticed)
                        seen = operator_labels(y, MISTAKE_SHARE if self.mistakes else 0.0, 0, d, t)
                        ag.confirm_y = np.where(seen == STEADY, 0, seen)
                    else:
                        ag.confirm_y = None
                    if not pkts:
                        series.append({"device": d, "err_mean": last_err[d], "err_max": last_err[d], "alert_frac": 0.0, "family": "benign"})
                        continue
                    res = ag.process(pkts)
                    errs, alert, times = res["error"], res["alert"], res["t"]
                    n_rows += len(pkts)
                    slow_rows = y == STEADY
                    self.slow[0] += int(alert[slow_rows].sum()); self.slow[1] += int(slow_rows.sum())
                    attack_rows = y > 0
                    if attack_rows.any():
                        fam_now = CLASSES[int(np.bincount(y[attack_rows]).argmax())]
                    # A device carrying the slow attacker is under attack all the time, so an alert on it is right even on its own normal rows:
                    # those rows are not counted as false alarms (with or without the extra rules, so the two compare).
                    attacked = self.scenario == "lab_slow" and d in operator_demo.SLOW_DEVICES and t > lo + 30.0
                    for k in np.unique(y):
                        if k < 0 or (attacked and k == BENIGN):
                            continue
                        m = y == k
                        flagged = int(alert[m].sum())
                        row = self.by_family.setdefault(CLASSES[int(k)], [0, 0]); row[0] += flagged; row[1] += int(m.sum())
                        c = self.counters
                        c["rows"] += int(m.sum())
                        if k == BENIGN:
                            c["fp"] += flagged; c["tn"] += int(m.sum()) - flagged
                            tally[2] += flagged; tally[3] += int(m.sum())
                        else:
                            c["tp"] += flagged; c["fn"] += int(m.sum()) - flagged
                            tally[0] += flagged; tally[1] += int(m.sum())
                    prev = np.concatenate([[self.prev_alert.get(d, False)], alert[:-1]])
                    self.prev_alert[d] = bool(alert[-1])
                    onset = np.flatnonzero(alert & ~prev)
                    if len(onset):
                        j = int(onset[0])
                        self.counters["alerts"] += 1
                        events.append({"type": "alert", "device": d, "device_name": self.names[d], "true_family": CLASSES[int(y[j])] if y[j] >= 0 else "cooldown", "error": float(errs[j]),
                                       "threshold": ag.threshold, "elapsed": round(t - lo, 2), **explain_alert(ag, res, j)})
                    for s in sources[d].segments:                   # detection delay: first alert row inside each attack window
                        if isinstance(s, dict):                     # generated sources list their attacks as dicts
                            s = lab.Segment(s["kind"], s["start"], s["end"], s["intensity"])
                        key = (d, s.start)
                        if key in done_seg or not (s.start <= t):
                            continue
                        inside = (times >= s.start) & (times < s.end) & alert
                        if inside.any():
                            done_seg.add(key)
                            rec = {"device": d, "family": s.kind, "seconds": round(float(times[np.flatnonzero(inside)[0]] - s.start), 3)}
                            self.delays.append(rec); events.append({"type": "delay", **rec})
                    scale = base_threshold / ag.threshold     # after a local re-baseline each device has its own threshold: draw all against one line
                    last_err[d] = float(errs.mean()) * scale
                    series.append({"device": d, "err_mean": last_err[d], "err_max": float(errs.max()) * scale, "alert_frac": float(alert.mean()), "family": CLASSES[int(np.bincount(y[y >= 0]).argmax())] if (y >= 0).any() else "benign"})
                if fed and not self.rounds_held:
                    for ev in fed.poll(t):
                        if ev["type"] == "round":
                            self.rounds.append(ev)
                            self.version = next(iter(self.agents.values())).scorer.version
                            self.threshold = next(iter(self.agents.values())).scorer.threshold
                        events.append(ev)
                    if self.zk and fed.busy and fed.future is not proving:
                        proving = fed.future
                        events.append({"type": "proving"})
                e2e = (time.perf_counter() - tick_start) * 1000.0
                self.lat.append(e2e)
                self.elapsed = t - lo
                self.recent.append((t, *tally))
                while self.recent and self.recent[0][0] <= t - RECENT_SECONDS:
                    self.recent.popleft()
                self.rows_per_s = n_rows / max(1e-6, time.perf_counter() - started)
                await self._emit({"type": "tick", "elapsed": round(self.elapsed, 2), "segment": {"family": fam_now, "remaining": None if hi is None else round(hi - t, 1)}, "series": series,
                                  "threshold": self.threshold, "model_version": self.version, "counters": self.counters, "latency_ms": round(e2e, 3), "rows_per_s": round(self.rows_per_s, 1),
                                  "recent": self.recent_rates(), "slow": {"alerted": self.slow[0], "total": self.slow[1]}, "operator": self.operator_state()})
                for ev in events:
                    await self._emit(ev)
                await asyncio.sleep(max(0.0, TICK - (time.perf_counter() - tick_start)))
            if fed and self.zk and fed.busy:   # proofs take minutes, often longer than the scenario: show that round too
                await self._emit({"type": "notice", "text": "The traffic has ended; waiting for the devices to finish proving the last round."})
                await asyncio.get_running_loop().run_in_executor(None, fed.future.exception)
                fed.next_round = float("inf")
                for ev in fed.poll(t):
                    if ev["type"] == "round":
                        self.rounds.append(ev)
                        self.version = next(iter(self.agents.values())).scorer.version
                    await self._emit(ev)
                await self._emit({"type": "notice", "text": ""})
            if fed:
                await asyncio.get_running_loop().run_in_executor(None, fed.drain)
        finally:
            if fed is not None and self.verifying is not None:  # also after Stop: re-check whatever rounds ran
                await self._recheck(fed)
            self.running = False
            await self._emit({"type": "state", "running": False, "mode": "lab"})

    async def _recheck(self, fed: LiveFederation) -> None:
        from .audit import verify_run

        def run() -> dict:
            fed.drain()
            return verify_run(fed.coord, self.verifying)

        try:
            self.verify_result = await asyncio.get_running_loop().run_in_executor(None, run)
        except Exception as exc:  # the page should say so, not lose the run
            self.verify_result = {"valid": False, "rounds_checked": 0, "problems": [{"round": 0, "client": None, "problem": f"{type(exc).__name__}: {exc}"}]}
        await self._emit({"type": "verify", **self.verify_result})
