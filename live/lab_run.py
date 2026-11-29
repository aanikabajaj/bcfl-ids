"""Headless real-time run: nine edge agents on lab traffic, optional live federated rounds, ground-truth scoring.

    python -m live.lab_run --model artifacts/ae_lab --split test --speed 10 --federate --round-seconds 120
    python -m live.lab_run --model artifacts/ae_lab --endless --speed 1 --hours 24 --log runtime/soak.jsonl      # soak test

`speed` is how many stream seconds pass per wall-clock second (1 = real time). The loop never waits for training:
federated rounds run in a worker thread and the new model is hot-swapped into every agent between two batches.
"""
from __future__ import annotations

import argparse
import json
import os
import time
from collections import deque
from pathlib import Path

import numpy as np

from bcfl_ae.federated import ae_config
from bcfl_ids.config import ARTIFACTS_DIR, BENIGN, CLASSES, DEVICE_IDS

from .edge import EdgeAgent
from .federation import Coordinator, LiveFederation, ModelRegistry
from .profile import NewServerVote, ServerVolumeVote
from .rebaseline import SpreadSample, apply_profile,crossfit_errors, operator_labels, rounds_held, threshold_from_errors, transient_novel_keep
from .scoring import ModelBundle
from .sources import STEADY, EndlessSource, RecordedSource

SPLITS = {"train": (60.0, 8160.0), "val": (8400.0, 9360.0), "test": (9600.0, 10830.0), "stealth": (10830.0, 12000.0)}


def rss_mb() -> float | None:
    try:
        import psutil
        return psutil.Process(os.getpid()).memory_info().rss / 1e6
    except Exception:
        return None


class Run:
    def __init__(self, a) -> None:
        self.a = a
        self.bundle = ModelBundle.load(Path(a.model))
        devices = [int(d) for d in a.devices] if a.devices else list(DEVICE_IDS)
        self.attackers = [int(d) for d in (a.attackers or [])] if a.attack else []
        self.agents = {d: self._make_agent(d) for d in devices}
        self.agent_restarts: dict[int, int] = {}
        if a.endless:
            self.sources = {d: EndlessSource(d, a.seed, drift_at=(getattr(a, 'drift_at', 0.0) or None), drift_gain=getattr(a, 'drift_gain', 1.0), drift_size=getattr(a, 'drift_size', 1.0), drift_kind=getattr(a, 'drift_kind', ''), drift_strength=getattr(a, 'drift_strength', 1.0), churn=(int(getattr(a, 'churn', 0) or 0) if d in (getattr(a, 'churn_devices', None) or []) else 0), churn_style=getattr(a, 'churn_style', 'uniform'), churn_session=float(getattr(a, 'churn_session', 0.0) or 0.0), steady=(float(getattr(a, 'steady', 0.0) or 0.0) if d in (getattr(a, 'steady_devices', None) or []) else 0.0), steady_from=float(getattr(a, 'drift_at', 0.0) or 0.0)) for d in devices}
            self.t0, self.t_end = 0.0, float("inf") if not a.hours else a.hours * 3600.0
        else:
            lo, hi = SPLITS[a.split]
            self.sources = {d: RecordedSource(d, a.seed, 12000.0, lo, hi) for d in devices}
            self.t0, self.t_end = lo, hi
        self.fed = None
        self.ledger = None
        if a.federate:
            if a.chain_rpc:
                from .chainqueue import BatchedChainLedger
                self.ledger = BatchedChainLedger(a.chain_rpc, Path(a.registry) / "chain_outbox")
            from bcfl_ae.detect import DetectParams
            params = DetectParams(method="pooled", q=getattr(a, "threshold_q", 0.995), window=self.bundle.window, trim_sites=int(getattr(a, "threshold_trim_sites", 0) or 0)) if getattr(a, "threshold_rule", "voted") == "pooled" else None
            coord = Coordinator(self.bundle, ModelRegistry(Path(a.registry)), ae_config(defence="proposed", rounds=1, seed=a.seed, lr=a.lr, local_epochs=1), ledger=self.ledger, params=params)
            coord.threshold_policy = getattr(a, 'threshold_policy', 'vote')
            coord.retention_min = getattr(a, 'retention_min', 0.0) or None
            if getattr(a, "anchor_rows", 0):
                from experiments_ae.lab_eval import load_split
                rng = np.random.default_rng(a.seed + 99)
                parts, own = [], {}
                for d in devices:
                    xv = np.asarray(load_split(d, "val")[0])
                    parts.append(xv[rng.choice(len(xv), size=min(a.anchor_rows, len(xv)), replace=False)])
                    own[d] = parts[-1]
                coord.set_anchor(np.concatenate(parts), getattr(a, "anchor_max", 1.25), by_device=own if getattr(a, "anchor_own", False) else None)
                coord.anchor_primary = bool(getattr(a, "anchor_primary", False))
            coord.peer_min = getattr(a, "peer_min", None)
            coord.rank_min = getattr(a, "rank_min", None)
            coord.attack_gap = getattr(a, "attack_gap", None)
            if getattr(a, "attack_replay_rows", 0):
                from experiments_ae.lab_eval import load_split
                rng2 = np.random.default_rng(a.seed + 77)
                parts = []
                for d in devices:
                    xt, yt, _ = load_split(d, "train")      # recorded attack rows from the train window, never the test window
                    idx = np.flatnonzero(np.asarray(yt) > 0)
                    if len(idx):
                        parts.append(np.asarray(xt[np.sort(rng2.choice(idx, size=min(a.attack_replay_rows, len(idx)), replace=False))]))
                if parts:
                    coord.set_attack_replay(np.concatenate(parts), getattr(a, "attack_min", 0.9))
            if getattr(a, "verify", False):
                self._start_verifying(coord, Path(a.registry), bool(getattr(a, "ipfs", False)))
            self.fed = LiveFederation(coord, self.agents, a.round_seconds, self.t0 + a.round_seconds)
            self.fed.drift_min = getattr(a, "drift_min", 0.0) or None
        # ground-truth accounting: [class][not flagged / flagged] for raw flags and for the smoothed alert
        self.raw = np.zeros((len(CLASSES), 2), dtype=np.int64)
        self.smo = np.zeros_like(self.raw)
        self.win_raw = np.zeros_like(self.raw)       # the same counts since the last log line, so drift over hours is visible
        self.win_smo = np.zeros_like(self.raw)
        self.win_onsets = 0
        self.alert_onsets = 0          # alert onsets while ground truth is normal
        self._last_alert: dict = {}
        self.phase_counts: dict = {}
        self.steady_counts: dict = {}
        self.onsets_by_device: dict = {}
        self.benign_rows_by_device: dict = {}
        self.tick_ms: deque = deque(maxlen=200_000)
        self.tick_in_round: deque = deque(maxlen=200_000)
        self.packets = 0
        self._rebaselined = False
        self.wall_start = time.time()

    def _profile(self, d: int):
        path = getattr(self.a, "profiles", "")
        if not path:
            return None
        import json as _json
        return np.asarray(_json.loads(Path(path).read_text()).get(str(d), []), dtype=np.int64)

    def _start_verifying(self, coord, registry: Path, ipfs: bool) -> None:
        """Give every device its own key, and keep signed updates and models so the rounds can be re-checked afterwards."""
        from bcfl_ids.signing import DeviceKey
        from bcfl_ids.storage import DEFAULT_IPFS_API, IpfsClient, UpdateStore

        from .audit import RunAudit

        self.keys = {d: DeviceKey() for d in self.agents}
        for d, agent in self.agents.items():
            agent.key = self.keys[d]
        store = UpdateStore(registry / "store", IpfsClient(DEFAULT_IPFS_API) if ipfs else None)
        coord.audit = RunAudit(store, {d: k.address for d, k in self.keys.items()})
        self.start_bundle = coord.bundle

    def verify(self) -> dict | None:
        """Replay the run's rounds from the ledger and the store. The chain is read when one is used."""
        coord = self.fed.coord if self.fed else None
        if coord is None or coord.audit is None:
            return None
        from .audit import recheck_live

        coord.audit.save(Path(self.a.registry) / "audit.json")
        if self.ledger is not None and getattr(self.ledger, "contract", None) is not None:
            self.ledger.flush(60)
            entries = self.ledger.entries
            read = lambda n: ("0x" + h) if (h := self.ledger.contract.functions.modelHash(n).call().hex().removeprefix("0x")).strip("0") else None
            source = "the chain"
        else:
            ledger = getattr(coord.ledger, "mirror", coord.ledger)   # the batched ledger keeps a local copy for when the chain is down
            entries = ledger.entries
            published = {m["round"]: m["model_hash"] for m in ledger.models}
            read, source = published.get, "the server's own ledger (no chain)"
        rows = {"anchor": coord.anchor, "anchor_by_device": coord.anchor_by_device, "attack_rows": coord.attack_rows}
        result = recheck_live(coord.audit.manifest(), entries, read, coord.audit.store, coord.audit.addresses, self.start_bundle, rows)
        return {**result, "ledger_read_from": source, "ipfs_files": coord.audit.store.ipfs_files, "local_files": coord.audit.store.local_files}

    def _make_agent(self, d: int):
        agent = self._build_agent(d)
        if getattr(self, "keys", None) and d in self.keys:
            agent.key = self.keys[d]   # a restarted agent is the same device
        slow = getattr(self.a, "slow_vote", None)
        if slow:
            agent.set_slow_vote(slow[0], int(slow[1]))
        if getattr(self.a, "new_server_vote", False):
            agent.new_server_vote = NewServerVote()
        if getattr(self.a, "server_volume_vote", False):
            agent.server_volume_vote = ServerVolumeVote()
        return agent

    def _build_agent(self, d: int):
        if d in self.attackers:
            from .poison import PoisonedAgent
            pa = PoisonedAgent(d, self.bundle, mode=self.a.attack, threshold_mode=self.a.threshold_mode, seed=self.a.seed)
            pa.max_update_rows = int(getattr(self.a, "update_rows", 0) or 0) or None
            return pa
        own = getattr(self.a, "own_models", None) or {}
        if str(d) in own:                       # a device on its own model: scores with it, stays outside federation
            from .scoring import ModelBundle
            agent = EdgeAgent(d, ModelBundle.load(Path(own[str(d)])), threshold_mode="global", seed=self.a.seed, own_model=True)
            agent.min_rows = 10**12
            return agent
        agent = EdgeAgent(d, self.bundle, threshold_mode=self.a.threshold_mode, seed=self.a.seed, train_margin=getattr(self.a, 'train_margin', 0.0) or None, novelty_k=getattr(self.a, 'novelty_k', 0) or None, learn_seconds=getattr(self.a, 'learn_seconds', 300.0), known_endpoints=self._profile(d))
        agent.min_rows = int(getattr(self.a, "min_rows", 500) or 500)
        agent.max_update_rows = int(getattr(self.a, "update_rows", 0) or 0) or None
        agent.track_endpoints = bool(getattr(self.a, "rebaseline_novel_persist", 0.0)) or bool(getattr(self.a, "rebaseline_confirmed_only", False))
        if int(getattr(self.a, "rebaseline_spread", 0) or 0):
            agent.track_endpoints = True
            agent.spread = SpreadSample(self.a.rebaseline_spread, seed=self.a.seed * 100 + d)
        return agent

    def _process(self, d: int, pkts):
        """One agent's step. A crash restarts that agent from the current model (it loses its buffers) and nothing else stops."""
        try:
            return self.agents[d].process(pkts)
        except Exception as exc:
            self.agent_restarts[d] = self.agent_restarts.get(d, 0) + 1
            print(f"agent {d} crashed ({type(exc).__name__}: {exc}); restarting it", flush=True)
            fresh = self._make_agent(d)
            if self.fed:
                fresh.install(self.fed.coord.current_bundle())
            self.agents[d] = fresh
            return None

    # --------------------------------------------------------------- main loop
    def _rebaseline(self, mode: str) -> dict:
        """One operator-triggered re-baseline after a lasting change in normal behaviour. Every agent trains on the rows the operator has
        confirmed as normal since the change. mode 'local': each agent keeps its own adapted model and threshold (no sharing).
        mode 'federated': the agents' updates are averaged (size-weighted) into one model, with a threshold from the agents' own held-back
        confirmed rows, installed on every agent."""
        import torch

        from bcfl_ae.federated import local_train
        from bcfl_ae.model import Autoencoder, row_errors
        from bcfl_ids.model import load_flat, to_flat

        first = next(iter(self.agents.values()))
        w0 = to_flat(first.scorer.model).clone()
        cfg = ae_config(defence="fedavg", rounds=1, seed=self.a.seed, lr=1e-3, local_epochs=5)
        trained = {}
        for d, ag in self.agents.items():
            with ag.lock:
                tr, va = list(ag.train_rows), list(ag.val_rows)
                meta = list(ag.train_meta)
                val_times = list(ag.val_times)
                if ag.spread is not None:        # train on the sample of the whole confirmed period instead of the latest rows
                    tr, meta = ag.spread.items()
            if len(tr) < 100 or len(va) < 10:
                continue
            scale = ag.scorer.scale
            confirm_from = (getattr(self.a, "drift_at", 0.0) or 0.0) + self.a.operator_confirm_after
            if getattr(self.a, "rebaseline_confirmed_only", False) and len(meta) != len(tr):
                raise RuntimeError(f"device {d}: row times are not aligned with the training buffer, cannot keep confirmed rows only")
            if len(meta) == len(tr) and meta:
                # Diagnostic: what the training buffer holds. "early" = rows from before the operator started confirming: they were admitted by
                # the detector alone, not by the operator. y > 0 attack rows, y < 0 the cool-down rows after an attack.
                mt, my = np.array([m[0] for m in meta]), np.array([m[2] for m in meta])
                early = mt < confirm_from
                self._comp = getattr(self, "_comp", {})
                self._comp[d] = {"rows": len(meta), "early": int(early.sum()), "attack": int((my > 0).sum()), "attack_early": int(((my > 0) & early).sum()),
                                 "cooldown": int((my == -1).sum()), "steady": int(((my == STEADY) & ~early).sum())}
                if getattr(self.a, "rebaseline_confirmed_only", False):
                    tr = [r for r, e in zip(tr, early) if not e]
                    meta = [m for m, e in zip(meta, early) if not e]
                    # The held-back validation rows set the threshold (and, federated, nothing else filters them): same rule.
                    if len(val_times) != len(va):
                        raise RuntimeError(f"device {d}: validation row times are not aligned, cannot keep confirmed rows only")
                    va = [r for r, vt in zip(va, val_times) if vt >= confirm_from]
                    if len(tr) < 100 or len(va) < 10:
                        continue
            persist = float(getattr(self.a, "rebaseline_novel_persist", 0.0) or 0.0)
            if persist > 0.0 and len(meta) == len(tr):
                keep = transient_novel_keep(np.array([m[0] for m in meta]), np.array([m[1] for m in meta], dtype=np.int64), ag.known_keys, persist,
                                            burst=float(getattr(self.a, "rebaseline_novel_burst", 0.0) or 0.0),
                                            shape=int(getattr(self.a, "rebaseline_novel_shape", 0) or 0))
                my = np.array([m[2] for m in meta]); mt = np.array([m[0] for m in meta])
                self._comp.setdefault(d, {}).update(dropped=int((~keep).sum()), dropped_attack=int(((~keep) & (my > 0)).sum()), dropped_early=int(((~keep) & (mt < confirm_from)).sum()),
                                                    dropped_steady=int(((~keep) & (my == STEADY)).sum()))
                self._dropped = getattr(self, "_dropped", {})
                self._dropped[d] = [int((~keep).sum()), int(len(keep))]
                tr = [r for r, kp in zip(tr, keep) if kp]
                if len(tr) < 100:
                    continue
            if ag.new_server_vote is not None and meta:
                # Servers the operator has just confirmed (and the endpoint check kept) are no longer unfamiliar to the new-server vote.
                kept = keep if persist > 0.0 and len(meta) == len(keep) else np.ones(len(meta), dtype=bool)
                ag.new_server_vote.accept(np.array([m[1] for m in meta], dtype=np.int64)[kept])
            drop_k = float(getattr(self.a, "rebaseline_drop_k", 0.0) or 0.0)
            if drop_k > 0.0:
                # Check on the confirmed rows: drop those the CURRENT model scores more than drop_k times its threshold. Rows of a new but
                # harmless behaviour sit moderately above the threshold; attack rows the operator wrongly confirmed sit far above it.
                arr = scale.apply(np.stack(tr).astype(np.float32))
                keep = row_errors(ag.scorer.model, arr) <= drop_k * float(ag.scorer.threshold)
                self._dropped = getattr(self, "_dropped", {})
                self._dropped[d] = [int((~keep).sum()), int(len(keep))]
                tr = [r for r, kp in zip(tr, keep) if kp]
                if len(tr) < 100:
                    continue
            zs = float(getattr(self.a, "rebaseline_drop_stretch", 0.0) or 0.0)
            if zs > 0.0:
                # Stretch check: cut the confirmed rows (in time order) into consecutive stretches and drop those whose typical error under the
                # CURRENT model is far above that of the other stretches (median over stretches + zs robust standard deviations, on log errors).
                # A new behaviour raises the error of every stretch alike; a wrongly confirmed attack window raises one stretch.
                arr = scale.apply(np.stack(tr).astype(np.float32))
                le = np.log10(row_errors(ag.scorer.model, arr) / float(ag.scorer.threshold) + 1e-6)
                size = int(getattr(self.a, "rebaseline_stretch_rows", 200))
                parts = np.array_split(np.arange(len(le)), max(1, len(le) // size))
                st = np.array([np.median(le[p]) for p in parts])
                med = float(np.median(st)); sd = 1.4826 * float(np.median(np.abs(st - med))) + 0.05
                bad = [p for p, s in zip(parts, st) if s > med + zs * sd]
                keep = np.ones(len(le), dtype=bool)
                for p in bad:
                    keep[p] = False
                self._dropped = getattr(self, "_dropped", {})
                self._dropped[d] = [int((~keep).sum()), int(len(keep))]
                tr = [r for r, kp in zip(tr, keep) if kp]
                if len(tr) < 100:
                    continue
            if getattr(self.a, "rebaseline_block_val", False):
                # The validation rows are a random 15% of the same stream as the training rows, so each has near-identical neighbours in the training set
                # (the extractor's statistics change slowly) and its error is much lower than that of rows from the next stretch of time. The
                # threshold then comes out far too low (measured: 100x lower than the original). Hold out the LAST fifth of the confirmed rows in time order.
                cut = int(len(tr) * 0.8)
                tr, va = tr[:cut], tr[cut:]
            if getattr(self.a, "rebaseline_crossfit", False):
                # Blocked cross-fit: the confirmed rows are cut into K consecutive time blocks; each block is scored by a model trained on the other
                # blocks, so its errors are out-of-sample and cover every stretch (bursts included). The pooled errors replace the validation rows.
                # The model that is installed is trained on all the rows.
                k = int(getattr(self.a, "rebaseline_folds", 5))
                xa = torch.from_numpy(scale.apply(np.stack(tr).astype(np.float32)))
                self._oos = getattr(self, "_oos", {}); self._oos[d] = crossfit_errors(w0, xa, cfg, self.a.seed + d, k)
                trained[d] = (local_train(Autoencoder(), w0, xa, cfg, torch.Generator().manual_seed(self.a.seed + d)), len(xa), None)
                continue
            x = torch.from_numpy(scale.apply(np.stack(tr).astype(np.float32)))
            trained[d] = (local_train(Autoencoder(), w0, x, cfg, torch.Generator().manual_seed(self.a.seed + d)), len(x), scale.apply(np.stack(va).astype(np.float32)))

        def model_of(w):
            m = Autoencoder()
            load_flat(m, w.clone())
            m.eval()
            return m

        def bundle(w, thr):
            return ModelBundle(w.numpy().copy(), first.scorer.scale.mean, first.scorer.scale.std, float(thr), first.scorer.window, first.scorer.meta, first.scorer.features)

        info = {"mode": mode, "agents_trained": sorted(trained), "dropped_by_check": getattr(self, "_dropped", {}), "composition": getattr(self, "_comp", {})}
        if not trained:
            return info
        if mode == "local":
            info["threshold_before_after"] = {}
            for d, (delta, n, va) in trained.items():
                w = w0 + delta
                errs = self._oos[d] if va is None else row_errors(model_of(w), va)
                adaptive = getattr(self.a, "rebaseline_adaptive", False)
                thr_new = threshold_from_errors(errs, getattr(self.a, "rebaseline_q", 0.99), float(getattr(self.a, "rebaseline_margin", 1.0)),
                                                q_lo=self.a.rebaseline_q_lo if adaptive else None, tail_ratio=getattr(self.a, "rebaseline_tail_ratio", 3.0))
                info["threshold_before_after"][str(d)] = [round(float(self.agents[d].scorer.threshold), 3), round(thr_new, 3), int(n), int(len(errs))]
                # Diagnostic: 99th percentile of the new model's error on 5 consecutive time blocks of the confirmed rows. If these differ a lot, a
                # threshold taken from any single block cannot represent the next stretch of time.
                with self.agents[d].lock:
                    allr = np.stack(list(self.agents[d].train_rows)).astype(np.float32)
                e_all = row_errors(model_of(w), self.agents[d].scorer.scale.apply(allr))
                info.setdefault("block_q99", {})[str(d)] = [round(float(np.quantile(b, 0.99)), 3) for b in np.array_split(e_all, 5)]
                self.agents[d].install(bundle(w, thr_new))
        else:
            sizes = torch.tensor([float(n) for _, n, _ in trained.values()])
            w = w0 + sum(delta * (n / sizes.sum()) for delta, n, _ in trained.values())
            m = model_of(w)
            thr = float(np.median([np.quantile(row_errors(m, va), 0.99) for _, _, va in trained.values()]))
            for ag in self.agents.values():
                ag.install(bundle(w, thr))
            info["threshold"] = thr
        return info

    def run(self) -> dict:
        a = self.a
        t, tick = self.t0, a.tick
        last_log = time.time()
        logf = open(a.log, "a") if a.log else None
        wall0 = time.time()
        while t < self.t_end:
            if a.seconds and t - self.t0 >= a.seconds:
                break
            t += tick
            if getattr(a, "rebaseline", "") and not self._rebaselined and t >= (getattr(a, "drift_at", 0.0) or 0.0) + a.operator_confirm_after + a.rebaseline_after:
                self._rebaselined = True
                print("rebaseline", self._rebaseline(a.rebaseline), "at", round(t), flush=True)
            batch_ms, n_batch = 0.0, 0
            for d in list(self.agents):
                pkts, y = self.sources[d].pop(t)
                if not pkts:
                    continue
                self.agents[d].diag_y = y
                if getattr(a, 'oracle_clean', False):
                    self.agents[d].oracle_y = y
                if getattr(a, 'operator_confirm_after', 0.0):
                    cy = operator_labels(y, float(getattr(a, 'operator_miss', 0.0) or 0.0), a.seed, d, t)
                    cy = np.where(cy == STEADY, 0, cy)        # the operator never notices the steady attacker
                    self.agents[d].confirm_y = cy
                    self.agents[d].confirm_from = (getattr(a, 'drift_at', 0.0) or 0.0) + a.operator_confirm_after
                res = self._process(d, pkts)
                if res is None:
                    continue
                batch_ms = max(batch_ms, (res["extract_s"] + res["score_s"]) * 1000)
                n_batch += len(pkts)
                flag, alert = res["flag"], res["alert"]
                for k in np.unique(y):
                    if k < 0:
                        continue
                    m = y == k
                    f1, f0, a1, a0 = int(flag[m].sum()), int((~flag[m]).sum()), int(alert[m].sum()), int((~alert[m]).sum())
                    for cube in (self.raw, self.win_raw):
                        cube[k, 1] += f1; cube[k, 0] += f0
                    for cube in (self.smo, self.win_smo):
                        cube[k, 1] += a1; cube[k, 0] += a0
                prev = np.concatenate([[False], alert[:-1]])
                onsets = int((alert & ~prev & (y == BENIGN)).sum())
                self.alert_onsets += onsets; self.win_onsets += onsets
                # Per device, with the alert state carried across ticks (the count above restarts at every tick, so one long alert is counted again each tick).
                last = self._last_alert.get(d, False)
                prev2 = np.concatenate([[last], alert[:-1]])
                self.onsets_by_device[d] = self.onsets_by_device.get(d, 0) + int((alert & ~prev2 & (y == BENIGN)).sum())
                self.benign_rows_by_device[d] = self.benign_rows_by_device.get(d, 0) + int((y == BENIGN).sum())
                if len(alert):
                    self._last_alert[d] = bool(alert[-1])
                # Per device and phase (before / after the operator's re-baseline): normal rows and how many of them were under an alert.
                ph = self.phase_counts.setdefault("post" if self._rebaselined else "pre", {}).setdefault(d, [0, 0])
                ph[0] += int((y == BENIGN).sum()); ph[1] += int((alert & (y == BENIGN)).sum())
                if (y == STEADY).any():
                    ph = self.steady_counts.setdefault("post" if self._rebaselined else "pre", {}).setdefault(d, [0, 0])
                    ph[0] += int((y == STEADY).sum()); ph[1] += int((alert & (y == STEADY)).sum())
            self.packets += n_batch
            if n_batch:
                self.tick_ms.append(batch_ms); self.tick_in_round.append(bool(self.fed and self.fed.busy))
            if self.fed and not rounds_held(a, self._rebaselined):
                for ev in self.fed.poll(t):
                    print(ev.get("type"), "round", ev.get("round"), "version", ev.get("version"), "participants", ev.get("participants"), "accepted", ev.get("accepted"),
                          "threshold", ev.get("threshold"), "clamped", ev.get("threshold_clamped"), "seconds", ev.get("seconds"), ev.get("error", ""), flush=True)
            sleep = wall0 + (t - self.t0) / a.speed - time.time()
            if sleep > 0:
                time.sleep(sleep)
            if logf and time.time() - last_log >= a.log_every:
                last_log = time.time()
                logf.write(json.dumps(self.snapshot(t)) + "\n"); logf.flush()
        if self.fed:
            self.fed.drain()
        if logf:
            logf.write(json.dumps(self.snapshot(t)) + "\n"); logf.close()
        return self.summary(t)

    # --------------------------------------------------------------- reporting
    def snapshot(self, t: float) -> dict:
        lat = np.asarray(list(self.tick_ms)[-2000:]) if self.tick_ms else np.zeros(1)

        def rates(c):
            tp, fn, fp, tn = int(c[1:, 1].sum()), int(c[1:, 0].sum()), int(c[BENIGN, 1]), int(c[BENIGN, 0])
            return {"detection": tp / (tp + fn) if tp + fn else None, "fpr": fp / (fp + tn) if fp + tn else None, "attack_rows": tp + fn, "benign_rows": fp + tn}
        first = next(iter(self.agents.values()))
        snap = {"wall_s": round(time.time() - self.wall_start, 1), "stream_t": round(t, 1), "packets": self.packets, "rss_mb": rss_mb(),
                "tick_ms_p50": float(np.percentile(lat, 50)), "tick_ms_p99": float(np.percentile(lat, 99)),
                "rounds": len(self.fed.rounds) if self.fed else 0, "round_errors": len(self.fed.errors) if self.fed else 0,
                "model_version": first.scorer.version, "threshold": first.scorer.threshold,
                "alerts": sum(a.counters["alerts"] for a in self.agents.values()),
                "extractor_entries": sum(a.extractor.size() for a in self.agents.values()),
                "buffered_rows": sum(len(a.train_rows) + len(a.val_rows) for a in self.agents.values()),
                "window_raw": rates(self.win_raw), "window_smoothed": rates(self.win_smo), "window_false_alert_onsets": self.win_onsets}
        self.win_raw[:] = 0; self.win_smo[:] = 0; self.win_onsets = 0
        return snap

    def summary(self, t_final: float) -> dict:
        def cube_summary(c):
            tp, fn = int(c[1:, 1].sum()), int(c[1:, 0].sum())
            fp, tn = int(c[BENIGN, 1]), int(c[BENIGN, 0])
            return {"detection_rate": tp / (tp + fn) if tp + fn else None, "false_positive_rate": fp / (fp + tn) if fp + tn else None, "tp": tp, "fn": fn, "fp": fp, "tn": tn,
                    "per_family_detection": {CLASSES[k]: float(c[k, 1] / c[k].sum()) for k in range(1, len(CLASSES)) if c[k].sum()}}
        lat = np.asarray(self.tick_ms) if self.tick_ms else np.zeros(1)
        in_round = np.asarray(self.tick_in_round, dtype=bool) if self.tick_in_round else np.zeros(1, dtype=bool)
        during = lat[in_round] if in_round.any() else None
        wall = time.time() - self.wall_start
        first = next(iter(self.agents.values()))
        return {"settings": {k: v for k, v in vars(self.a).items()}, "stream_seconds": round(t_final - self.t0, 1), "wall_seconds": round(wall, 1), "packets": self.packets,
                "packets_per_wall_second": round(self.packets / wall, 1), "raw": cube_summary(self.raw), "smoothed": cube_summary(self.smo),
                "alert_onsets_during_normal_traffic": self.alert_onsets,
                "normal_rows_and_alerted_by_phase_device": {ph: {str(k): v for k, v in sorted(dd.items())} for ph, dd in self.phase_counts.items()},
                "steady_rows_and_alerted_by_phase_device": {ph: {str(k): v for k, v in sorted(dd.items())} for ph, dd in self.steady_counts.items()},
                "false_alert_onsets_by_device": {str(k): v for k, v in sorted(self.onsets_by_device.items())},
                "benign_rows_by_device": {str(k): v for k, v in sorted(self.benign_rows_by_device.items())},
                "worst_tick_ms": {"p50": float(np.percentile(lat, 50)), "p95": float(np.percentile(lat, 95)), "p99": float(np.percentile(lat, 99)), "max": float(lat.max())},
                "tick_ms_while_a_round_runs": ({"p50": float(np.percentile(during, 50)), "p99": float(np.percentile(during, 99)), "max": float(during.max()), "ticks": int(len(during))} if during is not None else None),
                "round_errors": self.fed.errors if self.fed else [], "rounds": self.fed.rounds if self.fed else [], "swaps": self.fed.swaps if self.fed else [],
                "agent_restarts": self.agent_restarts, "attackers": self.attackers, "attack": self.a.attack,
                "chain": (self.ledger.status() if self.ledger else None),
                "final_model_version": first.scorer.version, "rss_mb": rss_mb()}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model", default=str(ARTIFACTS_DIR / "ae_lab"))
    p.add_argument("--own-model", action="append", default=[], metavar="DEVICE=DIR", help="score this device with its own model folder (see live/own_model.py); it stays outside federation. Repeatable")
    p.add_argument("--split", default="test", choices=list(SPLITS))
    p.add_argument("--devices", nargs="*")
    p.add_argument("--speed", type=float, default=10.0)
    p.add_argument("--tick", type=float, default=0.1, help="stream seconds per processing step")
    p.add_argument("--seconds", type=float, default=0.0, help="stop after this many stream seconds (0 = whole split)")
    p.add_argument("--hours", type=float, default=0.0, help="endless mode: stop after this many stream hours (0 = never)")
    p.add_argument("--endless", action="store_true")
    p.add_argument("--federate", action="store_true", help="live federated rounds, with the safeguards of --profile hardened applied by default")
    p.add_argument("--verify", action="store_true", help="with --federate: devices sign their updates, updates and models are stored by hash, and the rounds are re-checked at the end (live/audit.py; off by default)")
    p.add_argument("--ipfs", action="store_true", help="with --verify: store on the private IPFS node (a local folder if it is down)")
    p.add_argument("--allow-rounds", action="store_true", help="with --federate: run federated rounds despite the safeguards default of keeping them off. Without it no round changes the model, and --operator-confirm-after gives the drift-repair local re-baseline instead")
    p.add_argument("--no-safeguards", action="store_true", help="with --federate: leave the safeguards out (the behaviour before they became the default; unguarded rounds destroyed detection in the 24-hour soak)")
    p.add_argument("--round-seconds", type=float, default=120.0, help="stream seconds between federated rounds")
    p.add_argument("--registry", default=str(ARTIFACTS_DIR / "registry_run"))
    p.add_argument("--threshold-mode", default="global", choices=("global", "device"))
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--threshold-policy", default="vote", choices=("vote", "fixed"), help="fixed: keep the validated threshold across rounds")
    p.add_argument("--train-margin", type=float, default=0.0, help="train only on rows with error below this fraction of the threshold (0 = off)")
    p.add_argument("--retention-min", type=float, default=0.0, help="skip a round whose candidate lowers the error of alerted rows below this ratio (0 = off)")
    p.add_argument("--anchor-rows", type=int, default=0, help="trusted normal rows per device held by the coordinator to check each update (0 = off)")
    p.add_argument("--rank-min", type=float, default=None, help="reject an update with less than this share of its first-layer energy in 3 directions (random noise has about 0.13, honest updates 0.5 to 0.95 over 3 stream hours; try 0.3)")
    p.add_argument("--attack-gap", type=float, default=None, help="with --attack-replay-rows and --anchor-rows: reject an update whose error ratio on the attack rows is more than this below its ratio on the normal anchor rows (0.25 suggested); replaces --attack-min")
    p.add_argument("--peer-min", type=float, default=None, help="reject an update whose median cosine to the other updates is below this (e.g. 0.05)")
    p.add_argument("--attack-replay-rows", type=int, default=0, help="known attack rows per device held by the coordinator; reject updates that lower their error (0 = off)")
    p.add_argument("--attack-min", type=float, default=0.9, help="with --attack-replay-rows: reject if the error on the attack rows falls below this share of the current model's")
    p.add_argument("--rebaseline-q", type=float, default=0.99, help="with --rebaseline local: quantile of the held-out errors used as the new threshold")
    p.add_argument("--rebaseline-margin", type=float, default=1.0, help="with --rebaseline local: the new threshold is multiplied by this")
    p.add_argument("--rebaseline-crossfit", action="store_true", help="with --rebaseline local: threshold from out-of-sample errors of a blocked cross-fit over the confirmed rows (see _rebaseline)")
    p.add_argument("--rebaseline-drop-k", type=float, default=0.0, help="with --rebaseline: drop confirmed rows whose error under the current model exceeds this multiple of its threshold (0 = off)")
    p.add_argument("--rebaseline-drop-stretch", type=float, default=0.0, help="with --rebaseline: drop stretches of confirmed rows whose median error is more than this many robust deviations above the other stretches (0 = off)")
    p.add_argument("--rebaseline-stretch-rows", type=int, default=200, help="rows per stretch for --rebaseline-drop-stretch")
    p.add_argument("--rebaseline-novel-persist", type=float, default=None, help="with --rebaseline: drop confirmed rows of endpoints the device did not use in its first 30 min and that appear in fewer than this share of the window's 60 s buckets (0 = off)")
    p.add_argument("--rebaseline-novel-burst", type=float, default=None, help="with --rebaseline-novel-persist: drop those rows only in 60 s buckets holding more than this many times the median bucket's count of them, so steady churn is kept (0 = drop them in every bucket). Giving it makes --profile drift-repair use this instead of the shape check")
    p.add_argument("--rebaseline-novel-shape", type=int, default=None, help="endpoint check, used instead of the burst rule: drop unfamiliar-endpoint rows only in minutes with more than this many such endpoints, or on an endpoint with more than this many rows in a minute (0 = off; 250 in --profile drift-repair). docs/DRIFT_ADAPTATION.md")
    p.add_argument("--churn", type=int, default=0, help="endless mode: short normal exchanges per 5 min with servers from a pool of 300 (natural endpoint churn) on the --churn-devices")
    p.add_argument("--churn-devices", type=int, nargs="*", default=None)
    p.add_argument("--churn-session", type=float, default=0.0, help="each 5 min chunk's churn exchanges all start within one stretch of this many seconds (0 = spread over the chunk)")
    p.add_argument("--steady", type=float, default=0.0, help="endless mode: from --drift-at on, an attacker on the --steady-devices opens this many short upload exchanges per minute, evenly spaced, each with a new endpoint; the operator never notices it")
    p.add_argument("--steady-devices", type=int, nargs="*", default=None)
    p.add_argument("--server-volume-vote", action="store_true", help="also alert when a device sends a server it already uses more than 3 times the most it ever sent it in 10 s during its first 15 minutes (docs/KNOWN_SERVER.md; off by default)")
    p.add_argument("--new-server-vote", action="store_true", help="also alert on flagged traffic to endpoints the device did not use in its first 10 minutes, counted apart from its other traffic, so a sparse attacker on a busy device is seen. The minimum is learned per device (docs/SLOW_ATTACKER.md; off by default)")
    p.add_argument("--slow-vote", type=float, nargs=2, default=None, metavar=("SECONDS", "MIN_ROWS"), help="also alert when more than half the rows of the last SECONDS are flagged and there are at least MIN_ROWS of them; catches traffic too sparse for the model's own vote (10 20 suggested, docs/SLOW_ATTACKER.md; off by default)")
    p.add_argument("--churn-style", choices=["uniform", "varied"], default="uniform", help="uniform: every churn exchange has the same sizes and port; varied: duration, spacing, sizes and port differ per exchange")
    p.add_argument("--rebaseline-confirmed-only", action=argparse.BooleanOptionalAction, default=None, help="with --rebaseline: train only on rows from after the operator started confirming; older buffered rows were admitted by the detector alone and hold the attacks it missed (on in --profile drift-repair)")
    p.add_argument("--operator-miss", type=float, default=0.0, help="with --operator-confirm-after: probability that a 60 s stretch of attack traffic is wrongly confirmed as normal")
    p.add_argument("--rebaseline-spread", type=int, default=0, metavar="ROWS", help="with --rebaseline: train on an even sample of up to ROWS rows from the whole confirmed period, not the latest 30000 (150000 with --rebaseline-after 3600 repaired the timing drift, docs/DRIFT_ADAPTATION.md; 0 = off)")
    p.add_argument("--rebaseline-adaptive", action="store_true", help="with --rebaseline-crossfit: per-device quantile, --rebaseline-q-lo unless the tail is heavy, then --rebaseline-q")
    p.add_argument("--rebaseline-q-lo", type=float, default=0.97)
    p.add_argument("--rebaseline-tail-ratio", type=float, default=3.0)
    p.add_argument("--rebaseline-folds", type=int, default=5, help="number of time blocks for --rebaseline-crossfit")
    p.add_argument("--rebaseline-block-val", action="store_true", help="with --rebaseline: hold out the last fifth of the confirmed rows in time order for the threshold, instead of the random 15%% validation rows")
    p.add_argument("--profile", default="", choices=("", "hardened", "drift-repair"), help="'drift-repair' = --rebaseline local --rebaseline-crossfit --rebaseline-adaptive --rebaseline-novel-persist 0.2 --rebaseline-novel-shape 250 --min-rows 100, needs --operator-confirm-after (docs/DRIFT_ADAPTATION.md); 'hardened' = --update-rows 1500 --anchor-rows 300 --anchor-own --rank-min 0.3 --anchor-primary --drift-min 0.05 (docs/GATE_FIX.md)")
    p.add_argument("--hold-rounds-until-rebaseline", dest="hold_rounds", action="store_true", help="with --rebaseline: run no federated rounds until the operator's re-baseline has happened (a drift is handled by the operator action, not by automatic rounds)")
    p.add_argument("--update-rows", type=int, default=0, help="train each federated update on at most this many rows, so honest update sizes are comparable across devices with very different amounts of traffic (0 = all)")
    p.add_argument("--anchor-own", action="store_true", help="with --anchor-rows: test each update on the trusted rows of its own device instead of the pooled rows (docs/DATA_POISONING_AE.md)")
    p.add_argument("--anchor-primary", action="store_true", help="with an anchor, replace the direction test by the trusted-data check")
    p.add_argument("--anchor-max", type=float, default=1.25, help="reject an update that raises the anchor error by more than this factor")
    p.add_argument("--drift-at", type=float, default=0.0, help="endless mode: stream second from which normal traffic changes (0 = never)")
    p.add_argument("--drift-gain", type=float, default=1.0, help="packet-count factor for normal traffic after the drift")
    p.add_argument("--drift-min", type=float, default=0.0, help="run a federated round only when the running model flags at least this share of held-back normal rows (0 = always)")
    p.add_argument("--drift-size", type=float, default=1.0, help="packet-size factor for normal traffic after the drift")
    p.add_argument("--novelty-k", type=int, default=0, help="second signal: alert on this many packets to endpoints unseen during the learning period within 5 s (0 = off)")
    p.add_argument("--learn-seconds", type=float, default=300.0, help="stream seconds at the start used to learn each device's endpoints")
    p.add_argument("--profiles", default="", help="JSON of per-device endpoint profiles learned offline (artifacts/profiles_lab.json); replaces the learning period")
    p.add_argument("--drift-kind", default="", choices=("", "new_service", "timing", "stream_boost"), help="endless mode: a lasting change to normal behaviour from --drift-at on")
    p.add_argument("--drift-strength", type=float, default=1.0, help="how big the --drift-kind change is (new_service: 10 = a request every 0.2 s; timing: 2 = everything 6x faster)")
    p.add_argument("--min-rows", type=int, default=None, help="training rows an agent needs before it joins a round (default 500)")
    p.add_argument("--operator-confirm-after", type=float, default=0.0, help="EXPERIMENT: this many stream seconds after --drift-at, the operator confirms normal rows (from the lab truth) as training material even if alerted")
    p.add_argument("--rebaseline", default="", choices=("", "local", "federated"), help="EXPERIMENT: one operator-triggered re-baseline on the confirmed rows (needs --operator-confirm-after)")
    p.add_argument("--rebaseline-after", type=float, default=900.0, help="stream seconds of confirmed rows to collect before the re-baseline")
    p.add_argument("--threshold-rule", default="voted", choices=("voted", "pooled"), help="how federated rounds set the threshold: trimmed vote of site quantiles, or the pooled quantile of all sites' errors")
    p.add_argument("--threshold-q", type=float, default=0.995, help="quantile for --threshold-rule pooled")
    p.add_argument("--threshold-trim-sites", type=int, default=0, help="with --threshold-rule pooled: leave out this many sites from each end (by their own 99th percentile) before pooling, so a site reporting doctored statistics cannot move the threshold alone (1 recommended)")
    p.add_argument("--oracle-clean", action="store_true", help="DIAGNOSTIC: train only on rows the lab knows are normal")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--attack", default="", choices=("", "sign_flip", "scaling", "random", "lowrank", "evade", "flip"), help="make --attackers poisoned agents")
    p.add_argument("--attackers", nargs="*", help="device ids of the poisoned agents")
    p.add_argument("--chain-rpc", default="", help="commit trust verdicts to this chain through the batched, non-blocking ledger")
    p.add_argument("--log", default="")
    p.add_argument("--log-every", type=float, default=60.0, help="wall seconds between log lines")
    p.add_argument("--out", default="")
    a = p.parse_args()
    a.own_models = dict(s.split("=", 1) for s in a.own_model)
    apply_profile(a)
    if getattr(a, "rounds_off", False):
        print("federated rounds are off with the safeguards on; --allow-rounds runs them", flush=True)
    runner = Run(a)
    result = runner.run()
    if getattr(a, "verify", False):
        result["verify"] = runner.verify()
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(result, indent=1, default=float))
    print(json.dumps({k: v for k, v in result.items() if k not in ("settings", "rounds", "swaps")}, indent=1, default=float))


if __name__ == "__main__":
    main()
