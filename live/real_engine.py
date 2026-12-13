"""Live-page engine for the real devices (real_device/): the project's own edge agent, each device's own model
(artifacts/real_models/<name>), fed from a real_device capture's chunk folder, read as the pieces appear (or, for a
finished capture, as fast as they can be read - the same code path either way).

Same WebSocket events as the other two modes (tick, alert, delay, state), so the existing live page works with a
third "real" option in its mode select. One chosen device (`federate_device`) can also join an ordinary federated
round - the trust gate, signing, the ledger, IPFS and zero-knowledge proofs, exactly as the lab does - while every
other device keeps scoring with its own bypass agent. Ground truth, where known, comes from an attack_log.jsonl in
the same capture folder (real_device/attacks.py's format, or a hand-written one with the same fields), not from a
label a person assigned by hand.
"""
from __future__ import annotations

import asyncio
import json
import time
from collections import deque
from pathlib import Path

import numpy as np

from .explain_alert import explain_alert
from .real_source import PHONES, find_capture, load_attack_segments, make_agents, make_federating_agent, read_piece

RECENT_SECONDS = 300.0
# A device's own round length: how much of its own stream time passes between federated rounds. A slow device (a
# voice assistant, tens of packets/s) needs far longer than a phone's video (1,000+ packets/s) to collect enough
# training rows; see real_device/fit_eval_normal.py's SPARSE_DEVICES for its own vote window, same idea.
ROUND_SECONDS = {"": 90.0, "alexa": 300.0}
from bcfl_ids.config import ARTIFACTS_DIR
REGISTRY_REAL = ARTIFACTS_DIR / "registry_real"


class RealEngine:
    def __init__(self) -> None:
        self.running = False
        self.task: asyncio.Task | None = None
        self.listeners: set = set()
        self.devices = list(PHONES)                    # ["android", "iphone"]
        LABEL = {"android": "Android phone", "iphone": "iPhone", "alexa": "Amazon Echo"}
        self.names = {n: f"{LABEL.get(n, n)} ({ip})" for n, (ip, _dev) in PHONES.items()}
        # live/federation.py round records key reputation/rejected/checks by the numeric PHONES id (1, 2, ...), not the
        # string name used everywhere else here: the same dict carries both, so either kind of lookup finds the name.
        self.names.update({dev: self.names[n] for n, (_ip, dev) in PHONES.items()})
        self.source = ""                                # a captures/<name> folder; "" = auto-detect the newest one
        self.federate = False                           # android joins a real federated round (trust gate, signing, ledger, IPFS)
        self.verify = False                              # sign updates and re-check the rounds afterwards (needs federate)
        self.zk = ""                                      # "evidence" | "required" | "": each update is also proved in zero knowledge (needs verify)
        self.zk_prover = "snarkjs"                        # "native": rapidsnark in a container, faster (needs Docker)
        self.chain_rpc = ""                                # a real chain's RPC URL (e.g. http://127.0.0.1:8545, started by real_device/start_backing.py); "" = the in-memory ledger only
        self.federate_device = "android"                   # which real device federates; the rest keep scoring with their own bypass agent, unaffected
        self._reset()

    def _reset(self) -> None:
        self.elapsed = 0.0
        self.counters = {"rows": 0, "tp": 0, "fn": 0, "fp": 0, "tn": 0, "alerts": 0}
        self.by_family: dict[str, list[int]] = {}
        self.lat: deque = deque(maxlen=600)
        self.delays: list[dict] = []
        self.rows_per_s = 0.0
        self.agents: dict = {}
        self.version = 1
        self.threshold = 0.0
        self.window = 80
        self.now = 0.0
        self.recent: deque = deque()
        self.found_source = ""
        self.rounds: list[dict] = []
        self.verify_result: dict | None = None
        self.fed = None
        self.verifying: dict | None = None

    def configure(self, source: str | None = None, federate: bool | None = None, verify: bool | None = None,
                  zk: str | None = None, zk_prover: str | None = None, chain_rpc: str | None = None, federate_device: str | None = None) -> None:
        if chain_rpc is not None and not self.running:
            self.chain_rpc = chain_rpc
        if federate_device is not None and not self.running:
            if federate_device not in PHONES:
                raise ValueError(f"unknown device {federate_device}")
            self.federate_device = federate_device
        if source is not None and not self.running:
            self.source = source
        if federate is not None and not self.running:
            self.federate = bool(federate)
        if verify is not None and not self.running:
            self.verify = bool(verify)
        if zk_prover is not None and not self.running:
            from bcfl_ids import zk as zk_tools
            if zk_prover not in zk_tools.PROVERS:
                raise ValueError(f"unknown prover {zk_prover}")
            if zk_prover == "native" and (zk if zk is not None else self.zk) and not zk_tools.native_available():
                raise ValueError("the faster prover is not available: start Docker Desktop, or choose the standard prover")
            self.zk_prover = zk_prover
        if zk is not None and not self.running:
            from bcfl_ids import zk as zk_tools
            if zk not in ("", "evidence", "required"):
                raise ValueError(f"unknown proof mode {zk}")
            if zk and not zk_tools.available(zk_tools.ALIGN):
                raise ValueError("the zero-knowledge tools are not built (zk/scripts/build.ps1)")
            self.zk = zk

    def recent_rates(self) -> dict:
        tp, attack, fp, normal = (sum(r[i] for r in self.recent) for i in (1, 2, 3, 4))
        return {"seconds": RECENT_SECONDS, "tp": tp, "attack_rows": attack, "fp": fp, "benign_rows": normal}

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
        return {"running": self.running, "mode": "real", "source": self.found_source, "devices": self.devices,
                "scenario": "live", "loop": False, "elapsed": round(self.elapsed, 2), "counters": self.counters,
                "model_version": self.version, "threshold": self.threshold,
                "latency_ms": {"p50": float(np.percentile(lat, 50)), "p95": float(np.percentile(lat, 95)), "p99": float(np.percentile(lat, 99))},
                "rows_per_s": round(self.rows_per_s, 1), "delays": self.delays[-20:], "rounds": self.rounds[-10:],
                "federate": self.federate, "verify": self.verify, "verify_result": self.verify_result,
                "recent": self.recent_rates(), "slow": {"alerted": 0, "total": 0},
                "by_family": {k: {"flagged": v[0], "total": v[1]} for k, v in self.by_family.items()},
                "operator": {"stage": "ready", "seconds_left": None, "result": None, "mistakes": False}}

    async def _emit(self, msg: dict) -> None:
        text = json.dumps(msg, default=float)
        for ws in list(self.listeners):
            try:
                await ws.send_text(text)
            except Exception:
                self.listeners.discard(ws)

    def _score_piece(self, p: Path, agents: dict, segments: dict, st: dict) -> tuple[dict, list[dict]]:
        """One piece, fully synchronous (no `await`): reading the file and every agent's scoring is CPU-bound pure
        Python/numpy/torch work, run off the event loop's thread (see the call site) so a backlog of many pieces
        does not also freeze the dashboard's own requests - the same reason live/lab_engine.py offloads its
        CPU-bound steps the same way. Reads and writes `st` (gap_offset, raw_last_t, t0, prev_alert, last_err,
        done_seg, n_rows): safe because the caller awaits one call at a time, never two at once."""
        pkts, by_name = read_piece(p, agents)
        if not pkts:
            return {}, []
        if st["raw_last_t"] is not None and pkts[0].t > st["raw_last_t"]:
            st["gap_offset"] += pkts[0].t - st["raw_last_t"]
        for pk in pkts:
            pk.t -= st["gap_offset"]
        st["raw_last_t"] = pkts[-1].t + st["gap_offset"]
        if st["t0"] is None:
            st["t0"] = pkts[0].t
        t0 = st["t0"]
        tally = [0, 0, 0, 0]
        series, events, fam_now = [], [], "benign"
        for name, ag in agents.items():
            pk_list = by_name.get(name, [])
            if not pk_list:
                series.append({"device": name, "err_mean": st["last_err"][name], "err_max": st["last_err"][name], "alert_frac": 0.0, "family": "benign"})
                continue
            res = ag.process(pk_list)
            errs, alert, times = res["error"], res["alert"], res["t"]
            st["n_rows"] += len(pk_list)
            y = np.zeros(len(pk_list), dtype=np.int8)
            row_family = np.array(["benign"] * len(pk_list), dtype=object)
            for s in segments.get(name, []):
                m = (times >= s["start"]) & (times < s["end"])
                if m.any():
                    y[m] = 1; row_family[m] = s["kind"]
            if (y == 1).any():
                fam_now = str(row_family[y == 1][-1])
            for k in (0, 1):
                m = y == k
                if not m.any():
                    continue
                label = "benign" if k == 0 else str(row_family[m][0])
                flagged = int(alert[m].sum())
                row = self.by_family.setdefault(label, [0, 0]); row[0] += flagged; row[1] += int(m.sum())
                c = self.counters; c["rows"] += int(m.sum())
                if k == 0:
                    c["fp"] += flagged; c["tn"] += int(m.sum()) - flagged; tally[2] += flagged; tally[3] += int(m.sum())
                else:
                    c["tp"] += flagged; c["fn"] += int(m.sum()) - flagged; tally[0] += flagged; tally[1] += int(m.sum())
            prev = np.concatenate([[st["prev_alert"][name]], alert[:-1]]) if len(alert) else np.empty(0, bool)
            if len(alert):
                st["prev_alert"][name] = bool(alert[-1])
            onset = np.flatnonzero(alert & ~prev) if len(alert) else np.empty(0, dtype=int)
            if len(onset):
                j = int(onset[0])
                self.counters["alerts"] += 1
                events.append({"type": "alert", "device": name, "device_name": self.names[name],
                               "true_family": str(row_family[j]), "error": float(errs[j]), "threshold": ag.threshold,
                               "elapsed": round(times[j] - t0, 2), **explain_alert(ag, res, j)})
            for s in segments.get(name, []):
                key = (name, s["start"])
                if key in st["done_seg"] or s["start"] > times[-1]:
                    continue
                inside = (times >= s["start"]) & (times < s["end"]) & alert
                if inside.any():
                    st["done_seg"].add(key)
                    rec = {"device": name, "family": s["kind"], "seconds": round(float(times[np.flatnonzero(inside)[0]] - s["start"]), 3)}
                    self.delays.append(rec); events.append({"type": "delay", **rec})
            st["last_err"][name] = float(errs.mean())
            series.append({"device": name, "err_mean": st["last_err"][name], "err_max": float(errs.max()), "alert_frac": float(alert.mean()), "family": str(row_family[-1])})
        last_t = pkts[-1].t
        self.elapsed = last_t - t0
        self.recent.append((last_t, *tally))
        while self.recent and self.recent[0][0] <= last_t - RECENT_SECONDS:
            self.recent.popleft()
        self.rows_per_s = st["n_rows"] / max(1e-6, time.perf_counter() - st["started"])
        tick = {"type": "tick", "elapsed": round(self.elapsed, 2), "segment": {"family": fam_now, "remaining": None}, "series": series,
                "threshold": self.threshold, "model_version": self.version, "counters": self.counters,
                "rows_per_s": round(self.rows_per_s, 1), "recent": self.recent_rates(), "slow": {"alerted": 0, "total": 0},
                "operator": {"stage": "ready", "seconds_left": None, "result": None, "mistakes": False}}
        return tick, events

    async def _run(self) -> None:
        await self._emit({"type": "state", "running": True, "scenario": "live", "mode": "real"})
        loop = asyncio.get_running_loop()
        try:
            cap = Path(self.source) if self.source else find_capture()
            if cap is None:
                await self._emit({"type": "notice", "text": "No real_device capture found. Start real_device/live_capture.ps1 first."})
                return
            self.found_source = str(cap)
            chunks = cap / "chunks"
            segments = load_attack_segments(cap / "attack_log.jsonl")   # {phone: [{"kind","start","end"}, ...]}
            self.agents = agents = make_agents()
            fed = None
            if self.federate:
                fed = await loop.run_in_executor(None, self._build_federation, agents)
            self.threshold = max(ag.threshold for ag in agents.values())
            self.window = max(getattr(ag.vote, "window_rows", None) or getattr(ag.vote, "window", 0) for ag in agents.values())
            st = {"gap_offset": 0.0, "raw_last_t": None, "t0": None, "n_rows": 0, "started": time.perf_counter(),
                  "prev_alert": {n: False for n in agents}, "last_err": {n: 0.0 for n in agents}, "done_seg": set()}
            seen: set[str] = set()
            stop_marker = cap / "STOP"
            await self._emit({"type": "notice", "text": f"Reading {cap}" + (f" ({self.federate_device} federates a real round every {ROUND_SECONDS.get(self.federate_device, ROUND_SECONDS['']):g} s of its own stream time)" if fed else "")})
            while self.running:
                new = sorted(p for p in chunks.glob("chunk_*.pcap") if p.name not in seen)
                if not new:
                    if stop_marker.exists():
                        break
                    await asyncio.sleep(0.5)
                    continue
                for p in new:
                    tick_start = time.perf_counter()
                    tick, events = await loop.run_in_executor(None, self._score_piece, p, agents, segments, st)
                    seen.add(p.name)
                    if fed is not None and st["t0"] is not None and tick:
                        for ev in await loop.run_in_executor(None, fed.poll, st["t0"] + self.elapsed):
                            if ev["type"] == "round":
                                self.rounds.append(ev)
                                self.version = max(ag.scorer.version for ag in agents.values())
                                self.threshold = agents[self.federate_device].threshold
                            elif ev["type"] == "round_failed":   # otherwise invisible to status(): the round crashed outright, not just "skipped"
                                self.rounds.append({"type": "round", "round": None, "skipped": f"CRASHED: {ev['error']}", "version": None})
                            events.append(ev)
                        if self.zk and fed.busy and fed.future is not st.get("proving"):
                            st["proving"] = fed.future
                            events.append({"type": "proving"})
                    e2e = (time.perf_counter() - tick_start) * 1000.0
                    self.lat.append(e2e)
                    if tick:
                        tick["latency_ms"] = round(e2e, 3)
                        tick["threshold"] = self.threshold; tick["model_version"] = self.version
                        await self._emit(tick)
                    for ev in events:
                        await self._emit(ev)
                    if fed is not None:
                        await asyncio.sleep(0.05)   # a fast replay can otherwise race through every piece before a round's own
                                                     # background thread gets a fair share of the GIL to finish its training
                    if not self.running:     # a Stop request arrived while this piece was being scored in the thread pool
                        break
                await asyncio.sleep(0.02)
            if fed is not None:
                # Not fed.drain(): it waits for a still-running round but discards the result, so a round that
                # finishes exactly as a fast replay runs out of pieces (common here - a real round takes a second or
                # two, replaying a whole finished capture can take less) would complete correctly yet never appear
                # in self.rounds. Poll instead: same wait, but the normal completion path records and emits it.
                while fed.future is not None:
                    for ev in await loop.run_in_executor(None, fed.poll, st["t0"] + self.elapsed):
                        if ev["type"] == "round":
                            self.rounds.append(ev)
                            self.version = max(ag.scorer.version for ag in agents.values())
                            self.threshold = agents[self.federate_device].threshold
                        elif ev["type"] == "round_failed":
                            self.rounds.append({"type": "round", "round": None, "skipped": f"CRASHED: {ev['error']}", "version": None})
                        await self._emit(ev)
                    if fed.future is not None:
                        await asyncio.sleep(0.2)
                if self.verify and fed.coord.audit is not None:
                    self.verify_result = await loop.run_in_executor(None, self._recheck, fed)
                    await self._emit({"type": "verify", **self.verify_result})
        finally:
            self.running = False
            await self._emit({"type": "state", "running": False, "mode": "real"})

    def _build_federation(self, agents: dict):
        """Replace the chosen device's agent with a real federating one (make_federating_agent): starts from its own
        fitted model, but can take part in an ordinary live/federation.py round with the project's real gate, ledger
        and (with verify) signing and IPFS - exactly the lab's mechanism, run here on one real device's real traffic
        instead of simulated packets. Every other device is left scoring with its own bypass agent, unaffected."""
        import shutil

        from bcfl_ae.federated import ae_config

        from .federation import Coordinator, LiveFederation, ModelRegistry
        from .real_source import REAL_DIR
        from .scoring import ModelBundle

        device = self.federate_device
        agent = make_federating_agent(device)
        agent.max_update_rows = 8000   # bound one round's training time regardless of how much traffic piled up meanwhile
        agents[device] = agent
        if REGISTRY_REAL.exists():
            shutil.rmtree(REGISTRY_REAL)
        bundle = ModelBundle.load(REAL_DIR / device)
        ledger = None
        if self.chain_rpc:
            from .chainqueue import BatchedChainLedger
            ledger = BatchedChainLedger(self.chain_rpc, REGISTRY_REAL / "chain_outbox")
        coord = Coordinator(bundle, ModelRegistry(REGISTRY_REAL), ae_config(defence="proposed", rounds=1, seed=0, lr=1e-4, local_epochs=1), ledger=ledger)
        round_seconds = ROUND_SECONDS.get(device, ROUND_SECONDS[""])
        fed = LiveFederation(coord, {agent.device: agent}, round_seconds=round_seconds, first_at=round_seconds)
        fed.agent_timeout = 90.0   # training competes with this process's own packet-scoring threads for the GIL; the lab's 30 s default is tight here
        if self.verify:
            from .audit import start_verifying
            # chain_rpc here also makes the proof registry contract itself verify each proof on chain (AlignProofRegistry.sol),
            # not just record it off-chain as the lab's own default does; see live/chainqueue.py for the model/verdict ledger.
            proofs = {"mode": "align", "enforce": {"": "off", "evidence": "off", "required": "proof"}[self.zk], "prover": self.zk_prover, "chain_rpc": self.chain_rpc} if self.zk else None
            self.verifying = start_verifying(coord, {agent.device: agent}, REGISTRY_REAL, ipfs=True, proofs=proofs)
        return fed

    def _recheck(self, fed) -> dict:
        from .audit import verify_run
        try:
            return verify_run(fed.coord, self.verifying)
        except Exception as exc:
            return {"valid": False, "rounds_checked": 0, "problems": [{"round": 0, "client": None, "problem": f"{type(exc).__name__}: {exc}"}]}
