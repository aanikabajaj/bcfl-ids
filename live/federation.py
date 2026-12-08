"""Live federated learning: the coordinator that turns agent updates into a new, versioned global model.

A round has two exchanges, as in the simulator (the gate, reputation, trimmed mean and ledger rules are imported from
bcfl_ids, not copied):

  1. agents send `ClientUpdate`s (weight change, sample count); the coordinator gates, aggregates and builds a candidate;
  2. agents report error statistics of the candidate on their own held-back benign rows; the coordinator takes the
     trimmed vote of those as the new threshold, publishes the model to the registry and returns the new bundle.

Messages are plain tensors and dicts, so the transport (function call, WebSocket, Flower) can be swapped later.
"""
from __future__ import annotations

import json
import os
import shutil
import time
from pathlib import Path

import numpy as np
import torch

from bcfl_ae.detect import DetectParams, agree_threshold
from bcfl_ae.federated import ae_config
from bcfl_ids import zk
from bcfl_ids.config import ARTIFACTS_DIR, DEFENCES, REP_PROBATION, SimConfig
from bcfl_ids.defences import GateVerdict, aggregate, score_updates
from bcfl_ids.ledger import InMemoryLedger, canonical_hash
from bcfl_ids.simulator import weights_hash

from .edge import ClientUpdate
from .scoring import ModelBundle

REGISTRY_DIR = ARTIFACTS_DIR / "registry"


class ModelMismatch(Exception):
    """A model file does not have the hash recorded for it on the ledger."""


class ModelRegistry:
    """Versioned models on disk: registry/v1, v2, ... each with model.npz, meta.json, features.json. LATEST names the newest."""

    def __init__(self, root: Path = REGISTRY_DIR) -> None:
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    def latest(self) -> int | None:
        f = self.root / "LATEST"
        return int(f.read_text().strip()) if f.exists() else None

    def publish(self, bundle: ModelBundle, info: dict) -> int:
        version = (self.latest() or 0) + 1
        tmp = self.root / f".tmp_v{version}"
        if tmp.exists():
            shutil.rmtree(tmp)
        tmp.mkdir()
        np.savez_compressed(tmp / "model.npz", weights=np.asarray(bundle.weights), mean=bundle.mean, std=bundle.std, threshold=np.float64(bundle.threshold), window=np.int64(bundle.window))
        (tmp / "features.json").write_text(json.dumps(bundle.features))
        meta = {**bundle.meta, **info, "version": version, "published_at": time.time(), "model_hash": weights_hash(torch.from_numpy(np.asarray(bundle.weights, dtype=np.float32)))}
        (tmp / "meta.json").write_text(json.dumps(meta, indent=1, default=float))
        os.replace(tmp, self.root / f"v{version}")           # the version directory appears complete or not at all
        (self.root / "LATEST.tmp").write_text(str(version))
        os.replace(self.root / "LATEST.tmp", self.root / "LATEST")
        return version

    def load(self, version: int | None = None) -> ModelBundle:
        v = version if version is not None else self.latest()
        if v is None:
            raise FileNotFoundError("registry is empty")
        return ModelBundle.load(self.root / f"v{v}")

    def history(self) -> list[dict]:
        out = []
        for d in sorted(self.root.glob("v*"), key=lambda p: int(p.name[1:])):
            out.append(json.loads((d / "meta.json").read_text()))
        return out


class LiveFederation:
    """Runs federated rounds on a schedule without ever blocking packet processing.

    `poll(stream_t)` is called from the capture loop every tick. A round runs in a worker thread (agents train on a
    snapshot of their buffers). When it finishes, the new model is loaded from the registry and installed into every agent
    on the next poll, so the swap happens between two batches and no packet is scored by a half-updated model."""

    def __init__(self, coord: "Coordinator", agents: dict, round_seconds: float, first_at: float, bus=None) -> None:
        from concurrent.futures import ThreadPoolExecutor
        self.coord, self.agents, self.round_seconds = coord, agents, round_seconds
        self.bus, self.bus_retry_at, self.bus_cooldown = bus, 0.0, 60.0
        self.fallbacks: list[dict] = []
        self.agent_timeout = 30.0
        self.drift_min: float | None = None   # skip a round unless the median share of normal rows flagged by the running model reaches this
        self.next_round = first_at
        self.pool = ThreadPoolExecutor(max_workers=1)
        self.future = None
        self.rounds: list[dict] = []
        self.swaps: list[dict] = []
        self.errors: list[str] = []
        self.verified: ModelBundle | None = None     # the last round's model, once its hash has been checked

    @property
    def busy(self) -> bool:
        return self.future is not None

    def _gather(self, agents: list, call, what: str) -> tuple[list, list[dict]]:
        """Run `call(agent)` for every agent in parallel. An agent that raises or takes longer than `agent_timeout` is
        left out of the round and reported; it never stops the round."""
        from concurrent.futures import ThreadPoolExecutor, TimeoutError as FutureTimeout

        ex = ThreadPoolExecutor(max_workers=max(1, len(agents)))
        futures = {a.device: ex.submit(call, a) for a in agents}
        deadline = time.time() + self.agent_timeout
        results, failed = [], []
        for a in agents:
            try:
                results.append((a, futures[a.device].result(timeout=max(0.0, deadline - time.time()))))
            except FutureTimeout:
                failed.append({"device": a.device, "stage": what, "error": f"no answer within {self.agent_timeout:g} s"})
            except Exception as exc:
                failed.append({"device": a.device, "stage": what, "error": f"{type(exc).__name__}: {exc}"})
        ex.shutdown(wait=False, cancel_futures=True)       # a hung agent thread is abandoned, not waited for
        return results, failed

    def _round(self, n: int) -> dict:
        """One round over the bus when there is one, otherwise (or when the bus fails) by direct calls."""
        if self.bus is not None and time.time() >= self.bus_retry_at:
            before = self.coord.round_no
            try:
                rec = self.bus.run_round(n)
                rec["transport"] = "flower"
                return rec
            except Exception as exc:
                self.fallbacks.append({"round": n, "reason": f"{type(exc).__name__}: {exc}"})
                self.bus_retry_at = time.time() + self.bus_cooldown
                if self.coord.round_no != before:            # the round was already half done on the coordinator: do not repeat it
                    return {"round": n, "skipped": "the bus failed during the round", "version": None, "records": [], "transport": "flower-failed", "fallback_reason": self.fallbacks[-1]["reason"]}
                rec = self._round_direct(n)
                rec["transport"] = "local-fallback"
                rec["fallback_reason"] = self.fallbacks[-1]["reason"]
                return rec
        rec = self._round_direct(n)
        rec["transport"] = "local"
        return rec

    def _round_direct(self, n: int) -> dict:
        t0 = time.time()
        ready = [a for a in self.agents.values() if a.ready()]
        if self.drift_min is not None and ready:
            sig, _ = self._gather(ready, lambda a: a.drift_rate(), "drift check")
            rates = [r for _, r in sig if r is not None]
            if rates and float(np.median(rates)) < self.drift_min:
                return {"round": n, "skipped": f"no drift: median share of normal rows flagged {np.median(rates):.3f} < {self.drift_min:g}", "version": None, "records": [], "drift_rate": float(np.median(rates))}
        got, failed = self._gather(ready, lambda a: a.make_update(self.coord.w, self.coord.cfg, n), "update")
        updates = [u for _, u in got]
        if self.coord.audit is not None:   # each device signs for the round number the ledger will record
            for a, u in got:
                a.sign_update(u, self.coord.audit.domain, self.coord.round_no + 1)
        if not updates:
            return {"round": n, "skipped": "no agent could contribute" if ready else "no agent had enough benign rows", "version": None, "records": [], "failed_agents": failed}
        ask = None
        if self.coord.proofs is not None:
            devices = {a.device: a for a, _ in got}
            ask = lambda d, announce, payload: devices[d].prove_update(announce, payload, self.coord.audit.domain)
        cand = self.coord.begin_round(updates, ask)
        stats, failed2 = ([], [])
        if cand is not None:
            answered, failed2 = self._gather([a for a, _ in got], lambda a: a.error_stats(cand), "statistics")
            if self.coord.audit is None:
                stats = [s for _, s in answered]
            else:
                domain, number = self.coord.audit.domain, self.coord.round_no
                stats = self.coord.check_reports([(a.device, s, a.sign_report(s, domain, number)) for a, s in answered])
        rec = self.coord.finish_round(stats)
        rec["seconds"] = round(time.time() - t0, 2)
        rec["participants"] = [a.device for a, _ in got]
        rec["failed_agents"] = failed + failed2
        return rec

    def _checked_round(self, n: int) -> dict:
        """A round, then the new model's hash check (in the worker thread, so waiting for the chain does not hold up packets)."""
        rec = self._round(n)
        self.verified = None
        if rec.get("version"):
            try:
                self.verified, rec["hash_check"] = self.coord.verified_load(rec["version"])
            except Exception as exc:               # unreadable or mismatching: do not install it
                rec["rejected_model"] = str(exc)
        return rec

    def poll(self, t: float) -> list[dict]:
        events: list[dict] = []
        if self.future is not None and self.future.done():
            fut, self.future = self.future, None
            try:
                rec = fut.result()
            except Exception as exc:        # a failed round must not stop packet processing; the old model stays live
                self.errors.append(f"{type(exc).__name__}: {exc}")
                return [{"type": "round_failed", "error": self.errors[-1]}]
            if rec.get("version") and self.verified is not None:
                for a in self.agents.values():
                    a.install(self.verified)
                self.swaps.append({"stream_t": round(t, 1), "version": rec["version"], "threshold": rec["threshold"]})
            slim = {k: v for k, v in rec.items() if k != "records"} | {"rejected": [r["client"] for r in rec.get("records", []) if not r["included"]],
                                                                    "reject_reasons": {str(r["client"]): r["reason"] for r in rec.get("records", []) if not r["included"]},
                                                                    "checks": {str(r["client"]): {k: r[k] for k in ("norm_ratio", "cosine", "rank_share", "attack_ratio", "anchor_ratio") if k in r} for r in rec.get("records", [])},
                                                                    "reputation": {str(r["client"]): r["rep_after"] for r in rec.get("records", [])}}
            if self.coord.proofs is not None and rec.get("records"):   # what each device's proof showed, for the page
                slim["proofs"] = {str(r["client"]): {k: r["zk"].get(k) for k in ("proved", "size_ok", "direction_ok", "reason")} for r in rec["records"] if "zk" in r}
            self.rounds.append(slim)
            events.append({"type": "round", **slim})
        if self.future is None and t >= self.next_round:
            self.next_round = t + self.round_seconds
            self.future = self.pool.submit(self._checked_round, len(self.rounds) + len(self.errors) + 1)
        return events

    def drain(self) -> None:
        if self.future is not None:
            try:
                self.future.result()
            except Exception as exc:
                self.errors.append(f"{type(exc).__name__}: {exc}")
            self.future = None


class Coordinator:
    def __init__(self, bundle: ModelBundle, registry: ModelRegistry, cfg: SimConfig | None = None, ledger=None, params: DetectParams | None = None) -> None:
        self.cfg = cfg or ae_config(defence="proposed")
        self.defence = DEFENCES[self.cfg.defence]
        self.registry = registry
        self.ledger = ledger if ledger is not None else InMemoryLedger()
        self.params = params or DetectParams(window=bundle.window)
        self.bundle = bundle
        self.initial_threshold = float(bundle.threshold)
        self.threshold_band = (0.5, 2.0)
        self.threshold_policy = "vote"   # "fixed" keeps the validated threshold and only swaps the model weights
        # Attack-retention guard: skip a round whose candidate model scores the rows that raised alerts much lower than the current
        # model does (median over the agents' reports below this ratio). None = off.
        self.retention_min: float | None = None
        self.anchor: np.ndarray | None = None   # trusted-data check on updates, see set_anchor
        self.anchor_max = 1.25
        self.anchor_by_device: dict | None = None
        self.anchor_primary = False   # True: with an anchor, the direction test is replaced by the trusted-data check
        self.peer_min: float | None = None       # reject an update whose median cosine to the other updates is below this (needs 3+ updates)
        self.attack_rows: np.ndarray | None = None   # attack-replay check, see set_attack_replay
        self.attack_min = 0.9
        self.attack_gap: float | None = None     # with an anchor: reject when (error ratio on attack rows) - (ratio on normal rows) < -attack_gap; replaces attack_min
        self.rank_min: float | None = None       # reject an update whose first-layer energy is spread over many directions (random noise), see rank_share
        self.proofs = None   # distributed.zkphase.RoundProofs: zero-knowledge proofs of each update (off by default, needs self.audit)
        self.audit = None   # live.audit.RunAudit: signed updates, the store and the manifest for a re-check (off by default)
        self.w =torch.from_numpy(np.asarray(bundle.weights, dtype=np.float32)).clone()
        self.round_no = 0
        self.history: list[dict] = []
        self._pending: dict | None = None
        self._registered: set[int] = set()
        self._published: dict[int, int] = {}    # registry version -> round, for the versions this coordinator published
        if registry.latest() is None:
            registry.publish(bundle, {"round": 0, "note": "initial model"})

    def attach_audit(self, audit) -> None:
        """Turn on signed updates and reports (live/audit.py). Signatures are bound to this ledger."""
        audit.domain = self.ledger.domain
        self.audit = audit

    def check_reports(self, reports: list[tuple[int, dict, bytes | None]]) -> list[dict]:
        """The error statistics to vote with. When verifying, only those signed by their device, and they are kept."""
        if self.audit is None:
            return [report for _, report, _ in reports]
        return self.audit.reports(self.round_no, reports)

    def recorded_hash(self, round_no: int) -> tuple[str | None, str]:
        """The hash the ledger holds for the model of `round_no`, and where it was read. With the batched chain ledger the chain is read once
        this round's commit is confirmed (it waits briefly); until then, or with the chain down, the server's local copy is used and said so."""
        if hasattr(self.ledger, "chain_model_hash"):
            on_chain = self.ledger.chain_model_hash(round_no)
            if on_chain is not None:
                return on_chain, "the chain"
            source = "the server's local copy (not yet confirmed on the chain)"
        else:
            source = "the chain" if getattr(self.ledger, "backend", "") == "chain" else "the in-memory ledger (no chain)"
        found = [m["model_hash"] for m in self.ledger.models if m["round"] == round_no]
        return (found[-1] if found else None), source

    def verified_load(self, version: int) -> tuple[ModelBundle, str]:
        """The registry's `version`, only if its weights have the hash the ledger recorded for the round that published it. Raises
        ModelMismatch otherwise. This catches a model file changed or swapped after publication; it cannot catch a server that records the
        hash of a bad model, because the server is what writes the ledger."""
        round_no = self._published.get(version)
        if round_no is None:
            raise ModelMismatch(f"Model v{version} was not published by this coordinator, so the ledger has no hash for it.")
        expected, source = self.recorded_hash(round_no)
        bundle = self.registry.load(version)
        actual = weights_hash(torch.from_numpy(np.asarray(bundle.weights, dtype=np.float32).copy()))
        if expected is None or actual.lower().removeprefix("0x") != expected.lower().removeprefix("0x"):
            raise ModelMismatch(f"Model v{version} does not match the hash recorded for round {round_no} in {source}.")
        return bundle, source

    def current_bundle(self) -> ModelBundle:
        """The newest model a restarted agent may take: the verified latest publication, else the model held in memory."""
        if self._published:
            try:
                return self.verified_load(max(self._published))[0]
            except Exception:
                pass
        return self.bundle

    def set_anchor(self, rows: np.ndarray, max_ratio: float = 1.25, by_device: dict | None = None) -> None:
        """A small set of trusted normal rows (signed-log, unscaled) held by the coordinator, as the model's own validation set was.
        `by_device` ({device: rows}, optional): test each update on the trusted rows of ITS OWN device instead of the pooled set. An honest update
        trained on that device's traffic lowers the error there, a data-poisoned one raises it; the pooled test also penalises honest updates
        whenever the devices' traffic differs (see docs/DATA_POISONING_AE.md). The pooled rows are used for devices without their own rows."""
        self.anchor = np.asarray(rows, dtype=np.float32)
        self.anchor_max = float(max_ratio)
        self.anchor_by_device = {int(d): np.asarray(r, dtype=np.float32) for d, r in by_device.items()} if by_device else None

    def set_attack_replay(self, rows: np.ndarray, min_ratio: float = 0.9) -> None:
        """A small set of known attack rows (signed-log, unscaled) held by the coordinator. An update that lowers the error on them
        below `min_ratio` of the current model's error is teaching the model to accept attacks, and is rejected."""
        self.attack_rows = np.asarray(rows, dtype=np.float32)
        self.attack_min = float(min_ratio)

    @staticmethod
    def peer_cosines(stack: torch.Tensor) -> list[float]:
        """For each update, the median cosine to every other update. Random noise points nowhere in particular, so it scores about 0
        against every peer, while honest updates share a direction. Unlike the cosine to the median update, the cheater is not part
        of the reference it is compared with."""
        n = len(stack)
        unit = stack / stack.norm(dim=1, keepdim=True).clamp_min(1e-12)
        cos = unit @ unit.T
        return [float(torch.cat([cos[i, :i], cos[i, i + 1 :]]).median()) for i in range(n)]

    @staticmethod
    def rank_share(delta: torch.Tensor, k: int = 3) -> float:
        """Share of the first weight matrix's update energy in its k strongest directions. An update computed from traffic is
        built from a few directions (low rank). Isotropic random noise spreads evenly over all of them."""
        w = delta[: 64 * 115].reshape(64, 115)
        s = torch.linalg.svdvals(w)
        return float((s[:k] ** 2).sum() / (s ** 2).sum().clamp_min(1e-20))

    def _anchor_ratios(self, stack: torch.Tensor, rows: np.ndarray | None = None) -> list[float] | None:
        """Error on the anchor rows (or on `rows`) after applying each update, relative to the error of the current model."""
        rows = self.anchor if rows is None else rows
        if rows is None or len(rows) == 0:
            return None
        from bcfl_ae.model import Autoencoder, row_errors
        from bcfl_ids.model import load_flat
        from bcfl_ids.scaler import Scale

        x = Scale(self.bundle.mean, self.bundle.std).apply(rows)

        def err(w: torch.Tensor) -> float:
            m = Autoencoder()
            load_flat(m, w.clone())
            m.eval()
            with torch.no_grad():
                return float(np.mean(row_errors(m, x)))
        base = max(err(self.w), 1e-12)
        out = []
        for d in stack:
            e = err(self.w + d)
            out.append(float("inf") if not np.isfinite(e) else e / base)
        return out

    def _own_anchor_ratios(self, stack: torch.Tensor, devices: list[int], pooled: list[float] | None) -> list[float] | None:
        """Per update: error on the trusted rows of the update's own device after applying it, relative to the current model's error there.
        Devices without their own rows keep the pooled ratio."""
        if not self.anchor_by_device:
            return pooled
        from bcfl_ae.model import Autoencoder, row_errors
        from bcfl_ids.model import load_flat
        from bcfl_ids.scaler import Scale

        scale = Scale(self.bundle.mean, self.bundle.std)

        def err(w: torch.Tensor, x: np.ndarray) -> float:
            m = Autoencoder()
            load_flat(m, w.clone())
            m.eval()
            with torch.no_grad():
                return float(np.mean(row_errors(m, x)))
        out, base = [], {}
        for i, d in enumerate(devices):
            rows = self.anchor_by_device.get(int(d))
            if rows is None or len(rows) == 0:
                out.append(pooled[i] if pooled is not None else 1.0)
                continue
            x = scale.apply(rows)
            if d not in base:
                base[d] = max(err(self.w, x), 1e-12)
            e = err(self.w + stack[i], x)
            out.append(float("inf") if not np.isfinite(e) else e / base[d])
        return out

    def begin_round(self, updates: list[ClientUpdate], ask=None) -> torch.Tensor | None:
        """Gate and aggregate. Returns the candidate weights, or None when nothing could be accepted."""
        self.round_no += 1
        n = self.round_no
        if self.audit is not None:
            updates = self.audit.accept(n, updates)
            if not updates:
                self._pending = {"round": n, "records": [], "kept": 0, "candidate": None}
                return None
            self.audit.start_round(n, self, updates)
        for u in updates:
            if u.device not in self._registered:
                if self.audit is not None:
                    self.ledger.register(u.device, self.audit.addresses[u.device])
                else:
                    self.ledger.register(u.device)
                self._registered.add(u.device)
        stack = torch.stack([u.delta for u in updates])
        zk_fields = None
        if self.proofs is not None:
            zk_fields = self.proofs.round(n, [u.device for u in updates], stack.numpy(), (self.audit.domain, self.audit.addresses) if self.audit is not None else None, ask)
        verdicts = score_updates(stack, self.cfg.cos_min, self.cfg.ratio_max) if len(updates) > 1 else [GateVerdict(1.0, 1.0, True, 100, "single client") for _ in updates]
        if not self.defence.gate:
            verdicts = [GateVerdict(v.cosine, v.norm_ratio, True, max(v.score, 50), "gate disabled") for v in verdicts]
        anchor_ratio = self._anchor_ratios(stack)
        if self.anchor_by_device:
            anchor_ratio = self._own_anchor_ratios(stack, [u.device for u in updates], anchor_ratio)
        attack_ratio = self._anchor_ratios(stack, self.attack_rows) if self.attack_rows is not None and len(self.attack_rows) else None   # not the anchor rows: that would be a different test
        peer = self.peer_cosines(stack) if len(updates) >= 3 else None
        shares = [self.rank_share(u.delta) for u in updates]
        keep, records = [], []
        for i, u in enumerate(updates):
            v = verdicts[i]
            if self.rank_min is not None and shares[i] < self.rank_min:
                v = GateVerdict(v.cosine, v.norm_ratio, False, 0, f"update is not built from traffic: only {shares[i]:.2f} of its energy in 3 directions (honest updates keep more than {self.rank_min:g})")
            elif attack_ratio is not None and self.attack_gap is not None and anchor_ratio is not None and attack_ratio[i] - anchor_ratio[i] < -self.attack_gap:
                # An honest update that improves the model lowers the error on normal and on attack traffic together; an update that
                # teaches the model to accept attacks lowers it on the attacks only. Measured over 3 stream hours the absolute
                # ratio overlaps (honest 0.32 to 1.47), the gap does not much (honest p5 -0.26, evade mean -0.41).
                v = GateVerdict(v.cosine, v.norm_ratio, False, 0, f"lowers the error on known attack traffic ({attack_ratio[i]:.2f}) far below that on normal traffic ({anchor_ratio[i]:.2f})")
            elif attack_ratio is not None and self.attack_gap is None and attack_ratio[i] < self.attack_min:
                v = GateVerdict(v.cosine, v.norm_ratio, False, 0, f"lowers the error on known attack traffic to x{attack_ratio[i]:.2f}")
            elif peer is not None and self.peer_min is not None and peer[i] < self.peer_min:
                v = GateVerdict(v.cosine, v.norm_ratio, False, 0, f"points a different way from the other updates (median cosine {peer[i]:.2f})")
            elif anchor_ratio is not None and anchor_ratio[i] > self.anchor_max:
                # Trusted-data check: applying this update makes the model reconstruct known-normal traffic clearly worse. Unlike the
                # cosine check against the median update, this does not depend on how many other participants are honest.
                v = GateVerdict(v.cosine, v.norm_ratio, False, 0, f"raises the error on trusted normal data x{anchor_ratio[i]:.2f}")
            elif anchor_ratio is not None and self.anchor_primary and not v.passed and v.norm_ratio <= self.cfg.ratio_max:
                # With trusted data to judge by, the direction test against the median update is not needed, and it misfires when
                # most participants are compromised (the median is then the attack). The size test still applies.
                v = GateVerdict(v.cosine, v.norm_ratio, True, 60, "passed the trusted-data check (direction test not used)")
            rep_before = self.ledger.reputation(u.device)
            probation = self.defence.reputation and rep_before < REP_PROBATION
            included = v.passed and not probation
            rec = {"round": n, "client": u.device, "cosine": v.cosine, "norm_ratio": v.norm_ratio, "score": v.score, "gate_passed": v.passed,
                   "on_probation": probation, "included": included, "reason": v.reason if not probation or not v.passed else "passed the gate, but on probation",
                   "update_hash": weights_hash(u.delta)}
            if peer is not None:
                rec["peer_cosine"] = round(peer[i], 4)
            if attack_ratio is not None:
                rec["attack_ratio"] = round(attack_ratio[i], 4)
            if anchor_ratio is not None:
                rec["anchor_ratio"] = round(anchor_ratio[i], 4)
            rec["rank_share"] = round(shares[i], 4)
            if zk_fields is not None:
                admitted, why = zk.admits(self.proofs.enforce, zk_fields[u.device])
                if included and not admitted:
                    included = rec["included"] = False
                    rec["reason"] += f"; left out by the zero-knowledge enforcement: {why}"
                rec["zk"] = zk_fields[u.device]
            h = canonical_hash(rec)
            if self.audit is not None:
                entry = self.ledger.submit(n, u.device, v.score, rec["update_hash"], h, u.signature)
            else:
                entry = self.ledger.submit(n, u.device, v.score, rec["update_hash"], h)
            if zk_fields is not None and self.audit is not None:
                self.audit.proof_record(n, rec)
            records.append({**rec, "record_hash": h, "rep_before": entry["rep_before"], "rep_after": entry["rep_after"]})
            if included:
                keep.append(i)
        self._pending = {"round": n, "records": records, "kept": len(keep), "candidate": None}
        if not keep:
            return None
        sizes = torch.tensor([float(u.n) for u in updates])
        step = aggregate(stack[keep], sizes[keep], self.defence.agg, self.cfg.trim, self.cfg.krum_f)
        cand = self.w + step
        if not torch.isfinite(cand).all():
            cand = torch.nan_to_num(cand, nan=0.0, posinf=1e6, neginf=-1e6).clamp(-1e6, 1e6)
        self._pending["candidate"] = cand
        return cand

    def finish_round(self, stats: list[dict]) -> dict:
        """Threshold vote, registry publish. Returns the round record (version is None when the round was skipped)."""
        p, n = self._pending, self.round_no
        cand = p["candidate"]
        guard = None
        if cand is not None and stats and self.retention_min is not None:
            ratios = [float(s["alert_ratio"]) for s in stats if s.get("alert_ratio") is not None]
            if len(ratios) >= 2 and float(np.median(ratios)) < self.retention_min:
                guard = {"median_alert_ratio": float(np.median(ratios)), "limit": self.retention_min, "reporting": len(ratios)}
                cand = None
        if guard is not None:
            rec = {"round": n, "accepted": p["kept"], "version": None, "records": p["records"], "skipped": True, "retention_guard": guard}
            self.history.append(rec)
            if self.audit is not None:
                self.audit.outcome(n, None)
            if hasattr(self.ledger, "commit_pending"):
                self.ledger.commit_pending(n)
            return rec
        if cand is None or not stats:
            rec = {"round": n, "accepted": p["kept"], "version": None, "records": p["records"], "skipped": True}
            self.history.append(rec)
            if hasattr(self.ledger, "commit_pending"):   # the verdicts still belong on the chain
                self.ledger.commit_pending(n)
            return rec
        trim = self.cfg.trim if self.defence.robust_scaler else None
        voted = agree_threshold(stats, self.params, trim)
        # Guard rail: continuing to train on what looks normal makes the model better at everything, so the voted threshold can
        # creep down round after round. Keep it within a band around the threshold the model was validated with.
        lo, hi = self.threshold_band[0] * self.initial_threshold, self.threshold_band[1] * self.initial_threshold
        threshold = float(min(max(voted, lo), hi))
        if self.threshold_policy == "fixed":
            threshold = self.initial_threshold
        self.w = cand
        self.ledger.anchor_model(n, weights_hash(cand))
        if self.audit is not None:
            self.audit.model_published(n, cand)
            self.audit.outcome(n, float(threshold))
        self.bundle = ModelBundle(cand.numpy().copy(), self.bundle.mean, self.bundle.std, float(threshold), self.bundle.window, self.bundle.meta, self.bundle.features)
        version = self.registry.publish(self.bundle, {"round": n, "accepted": p["kept"], "rejected": [r["client"] for r in p["records"] if not r["included"]],
                                                     "reputation": {str(r["client"]): r["rep_after"] for r in p["records"]}})
        self._published[version] = n
        rec = {"round": n, "accepted": p["kept"], "version": version, "threshold": float(threshold), "voted_threshold": float(voted), "threshold_clamped": bool(threshold != voted),
               "records": p["records"], "model_hash": weights_hash(cand)}
        self.history.append(rec)
        return rec
