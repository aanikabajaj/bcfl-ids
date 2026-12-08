"""The edge agent: everything one IoT gateway runs. Packets in, per-packet verdicts out, plus local training.

    packets -> FeatureExtractor -> signed-log -> Scorer (autoencoder error) -> threshold -> StreamVote -> alert

The agent keeps its own benign-looking rows (rows that were not flagged and are not close to an alert) and, on request,
fine-tunes the global model on them and sends back only the weight change and a few error statistics. It has no
dependency on the web server or the coordinator, so the same class can run in a thread, a process or a container.
"""
from __future__ import annotations

import socket
import struct
import threading
import time
import zlib
from collections import deque
from dataclasses import dataclass

import numpy as np
import torch

from bcfl_ae.detect import client_error_stats
from bcfl_ae.federated import local_train
from bcfl_ae.model import Autoencoder, row_errors
from bcfl_ids.config import SimConfig
from bcfl_ids.data import signed_log
from bcfl_ids.model import load_flat

from .extractor import FeatureExtractor, Pkt
from .profile import EndpointProfile, NewServerVote, ServerVolumeVote, endpoint_keys
from .rebaseline import SpreadSample
from .scoring import ModelBundle, Scorer, TimedVote, make_vote


@dataclass
class ClientUpdate:
    device: int
    delta: torch.Tensor
    n: int
    signature: bytes | None = None  # the device's, only when the run is verified (live/audit.py)


class EdgeAgent:
    def __init__(self, device: int, bundle: ModelBundle, threshold_mode: str = "global", q: float = 0.99,
                 buffer_cap: int = 30000, val_cap: int = 4000, quarantine: float = 60.0, seed: int = 0,
                 train_margin: float | None = None, novelty_k: int | None = None, novelty_seconds: float = 5.0, learn_seconds: float = 300.0, known_endpoints: np.ndarray | None = None,
                 own_model: bool = False) -> None:
        self.device = device
        # own_model: `bundle` is a model fitted to this device's own normal traffic (live/own_model.py). The device scores with it and never takes part in
        # federated rounds or receives shared models (see docs/DEVICE4_OWN_MODEL.md: the shared model cannot separate a bursty device's normal traffic from attacks).
        self.own_model = own_model
        self.max_update_rows: int | None = None   # train a federated update on at most this many rows (see make_update); None = all
        self.min_rows = 500                       # training rows an agent needs before it takes part in a round
        # Operator confirmation (experiments only): from `confirm_from` on, the rows the operator has confirmed as normal (here taken from
        # the lab's ground truth in `confirm_y`) become training material even if the detector alerted on them. Models how a person would say
        # "this new behaviour is fine now"; without it, rows that raise alerts are never learned from.
        self.confirm_from: float | None = None
        self.confirm_y: np.ndarray | None = None
        # Second signal (live/profile.py): endpoints the device never used during its first `learn_seconds` of traffic. Off unless novelty_k is set.
        self.novelty_k, self.novelty_seconds, self.learn_seconds = novelty_k, novelty_seconds, learn_seconds
        self.profile = EndpointProfile()
        if known_endpoints is not None:      # a profile learned offline from the device's normal training traffic: no learning period needed
            self.profile.update(np.asarray(known_endpoints, dtype=np.int64))
            self.learn_seconds = 0.0
        self._addr: dict[str, int] = {}
        self._me: int | None = None
        self._t_first: float | None = None
        self._nov_times = np.empty(0)
        self._me_votes: dict[str, int] = {}
        # train_margin: only rows whose error is below train_margin x threshold become training material ("confidently normal" rows).
        self.train_margin = train_margin
        # oracle_y: diagnostic only. When the runner sets it to the lab's ground truth, only truly normal rows are kept.
        self.oracle_y: np.ndarray | None = None
        self.extractor = FeatureExtractor()
        self.scorer = Scorer(bundle)
        self.vote = make_vote(bundle)
        # Optional second vote over a longer stretch (a TimedVote), for traffic too sparse to reach the model's own vote minimum; an alert is raised
        # when either vote raises one. Off unless set (see set_slow_vote and docs/SLOW_ATTACKER.md). It is kept when a new model is installed.
        self.slow_vote: TimedVote | None = None
        # Optional vote over rows to unfamiliar endpoints only (live/profile.py, NewServerVote), for sparse traffic on busy devices. Off unless
        # set to a NewServerVote. It learns this device's endpoints and minimum from its first traffic and is kept when a new model is installed.
        self.new_server_vote: NewServerVote | None = None
        # Optional vote on how much is sent to each familiar server (live/profile.py, ServerVolumeVote). Off unless set; kept across model installs.
        self.server_volume_vote: ServerVolumeVote | None = None
        self.threshold_mode, self.q, self.quarantine = threshold_mode, q, quarantine
        self.local_threshold: float | None = None
        self.lock = threading.Lock()   # the capture loop appends rows while a federated round reads them from another thread
        self.train_rows: deque = deque(maxlen=buffer_cap)
        self.val_rows: deque = deque(maxlen=val_cap)
        # Experiments only (off by default): per training row, (time, remote endpoint), and the endpoints seen in the first `known_seconds`.
        self.track_endpoints = False
        self.known_seconds = 1800.0
        self.train_meta: deque = deque(maxlen=buffer_cap)
        self.val_times: deque = deque(maxlen=val_cap)      # time of every validation row, so confirmed-only can filter them too
        self.known_keys = np.empty(0, dtype=np.int64)
        # Optional even sample of all rows confirmed since `confirm_from`, for the re-baseline (needs track_endpoints). Off unless set.
        self.spread: SpreadSample | None = None
        self.diag_y: np.ndarray | None = None   # diagnostics only: the lab's true labels of the current batch, stored with each tracked row
        self._t_known0: float | None = None
        self.alert_rows: deque = deque(maxlen=600)   # rows seen during alerts: used to check that a candidate model has not learned to accept them
        self.rng = np.random.default_rng(seed * 100 + device)
        self.last_alert_t = -1e18
        self.in_alert = False
        # Per-device confirmation delay (seconds) chosen on validation data to meet a false-alert budget; see experiments_ae/lab_false_alerts.py.
        self.confirm_s = float((bundle.meta.get("params", {}).get("confirm_seconds") or {}).get(str(device), 0.0))
        self._run_start: float | None = None
        self.counters = {"packets": 0, "alerts": 0, "flagged": 0, "kept_for_training": 0}

    def set_slow_vote(self, seconds: float, min_rows: int) -> None:
        """Add the second vote: more than half of the rows of the last `seconds` flagged, with at least `min_rows` rows in view."""
        if seconds <= 0 or min_rows < 1:
            raise ValueError("slow vote needs seconds > 0 and min_rows >= 1")
        self.slow_vote = TimedVote(1_000_000, float(seconds), int(min_rows))   # bounded by time, not by a row count

    # ---------------------------------------------------------------- inference
    @property
    def threshold(self) -> float:
        return self.local_threshold if (self.threshold_mode == "device" and self.local_threshold is not None) else self.scorer.threshold

    def process(self, pkts: list[Pkt]) -> dict:
        """Score a batch of packets in capture order. Returns per-packet arrays and the time spent in each stage."""
        n = len(pkts)
        if n == 0:
            return {"t": np.empty(0), "error": np.empty(0), "flag": np.empty(0, bool), "alert": np.empty(0, bool), "extract_s": 0.0, "score_s": 0.0}
        t0 = time.perf_counter()
        x = signed_log(self.extractor.process(pkts)).astype(np.float32)
        t1 = time.perf_counter()
        times = np.fromiter((p.t for p in pkts), dtype=np.float64, count=n)
        errs = self.scorer.errors(x)
        thr = self.threshold
        flags = errs > thr
        alert_raw = self.vote.push_many(times, flags)
        rules = {"model": alert_raw}             # which rule raised each row, for the explanation shown with an alert
        if self.new_server_vote is not None:
            keys = self._keys(pkts)              # None until the device's own address is known
            if keys is not None:
                rules["new_server"] = self.new_server_vote.push(times, keys, flags, ~alert_raw)
                alert_raw = alert_raw | rules["new_server"]
        if self.server_volume_vote is not None:
            keys = self._keys(pkts)
            if keys is not None:
                sent = np.fromiter((self._ip(p.src_ip) == self._me for p in pkts), dtype=bool, count=n)
                sizes = np.fromiter((p.size for p in pkts), dtype=np.float64, count=n)
                rules["server_volume"] = self.server_volume_vote.push(times, keys, sent, sizes, ~alert_raw)
                alert_raw = alert_raw | rules["server_volume"]
        if self.slow_vote is not None:
            rules["slow"] = self.slow_vote.push_many(times, flags)
            alert_raw = alert_raw | rules["slow"]
        if self.novelty_k is not None:
            rules["new_endpoint"] = self._novelty(pkts, times)
            alert_raw = alert_raw | rules["new_endpoint"]
        alert = alert_raw
        if self.confirm_s > 0:
            # Confirmation delay: a run of positive votes is reported as an alert only after it has lasted `confirm_s` seconds.
            # Quarantine below still uses the raw vote, so rows of an unconfirmed run are never trained on either.
            alert = np.zeros(n, dtype=bool)
            for i in range(n):
                if alert_raw[i]:
                    if self._run_start is None:
                        self._run_start = times[i]
                    alert[i] = times[i] - self._run_start >= self.confirm_s
                else:
                    self._run_start = None
        t2 = time.perf_counter()
        quiet_since = np.empty(n)
        for i in range(n):
            if alert[i] and not self.in_alert:
                self.counters["alerts"] += 1
            self.in_alert = bool(alert[i])
            if alert_raw[i]:
                self.last_alert_t = times[i]
            quiet_since[i] = times[i] - self.last_alert_t
        # Rows outside an alert and its quarantine become local training material. Isolated flagged rows are kept on purpose:
        # dropping every flagged row would cut the benign error distribution at the threshold and drag the threshold down each round.
        ok = ~alert_raw & (quiet_since > self.quarantine)
        if self.oracle_y is not None and len(self.oracle_y) == n:
            ok &= self.oracle_y == 0
        if self.confirm_from is not None and self.confirm_y is not None and len(self.confirm_y) == n:
            ok = np.where(times >= self.confirm_from, self.confirm_y == 0, ok)
        # The margin applies to training rows only: the held-back validation rows must keep the whole benign error distribution,
        # otherwise the voted threshold is computed from a truncated distribution and collapses.
        train_ok = ok & (errs < self.train_margin * thr) if self.train_margin is not None else ok
        # Rows the operator has confirmed as normal are not alert evidence: the retention guard must not stop the model from learning them.
        evidence = alert_raw
        if self.confirm_from is not None and self.confirm_y is not None and len(self.confirm_y) == n:
            evidence = alert_raw & ~((times >= self.confirm_from) & (self.confirm_y == 0))
        if evidence.any():
            with self.lock:
                for row in x[evidence][-100:]:
                    self.alert_rows.append(row)
        if ok.any() and self.track_endpoints:
            # Experiments (operator re-baseline check): remember when and to which endpoint each training row belongs.
            keys = self._keys(pkts)
            if keys is None:
                keys = np.full(n, -1, dtype=np.int64)
            if self._t_known0 is None:
                self._t_known0 = float(times[0])
            early = times < self._t_known0 + self.known_seconds
            if early.any():
                self.known_keys = np.union1d(self.known_keys, np.unique(keys[early]))
            with self.lock:
                for i in np.flatnonzero(ok):
                    if self.rng.random() < 0.15:
                        self.val_rows.append(x[i])
                        self.val_times.append(float(times[i]))
                    elif train_ok[i]:
                        self.train_rows.append(x[i])
                        truth = int(self.diag_y[i]) if self.diag_y is not None and len(self.diag_y) == n else 0
                        self.train_meta.append((float(times[i]), int(keys[i]), truth))
                        if self.spread is not None and self.confirm_from is not None and times[i] >= self.confirm_from:
                            self.spread.add(x[i], (float(times[i]), int(keys[i]), truth))
            self.counters["kept_for_training"] += int(ok.sum())
        elif ok.any():
            with self.lock:
                for row, tr in zip(x[ok], train_ok[ok]):
                    if self.rng.random() < 0.15:
                        self.val_rows.append(row)
                    elif tr:
                        self.train_rows.append(row)
            self.counters["kept_for_training"] += int(ok.sum())
        self.counters["packets"] += n
        self.counters["flagged"] += int(flags.sum())
        self._calibrate(errs[ok])
        return {"t": times, "error": errs, "flag": flags, "alert": alert, "rules": rules, "x": x, "extract_s": t1 - t0, "score_s": t2 - t1}

    def _ip(self, s: str) -> int:
        """Address as an integer, the same value for the same address in every run (IPv4 as itself, anything else by checksum)."""
        v = self._addr.get(s)
        if v is None:
            try:
                v = struct.unpack("!I", socket.inet_aton(s))[0]
            except OSError:
                v = zlib.crc32(s.encode()) | (1 << 40)
            self._addr[s] = v
        return v

    def _keys(self, pkts: list[Pkt]) -> np.ndarray | None:
        """Remote endpoint (address, port) of every packet as one integer; None until the device's own address is known."""
        n = len(pkts)
        ip = self._ip
        if self._me is None:
            for p in pkts[:500]:
                self._me_votes[p.src_ip] = self._me_votes.get(p.src_ip, 0) + 1
                self._me_votes[p.dst_ip] = self._me_votes.get(p.dst_ip, 0) + 1
            if sum(self._me_votes.values()) >= 400:
                self._me = ip(max(self._me_votes, key=self._me_votes.get))
            else:
                return None
        src = np.fromiter((ip(p.src_ip) for p in pkts), dtype=np.int64, count=n)
        dst = np.fromiter((ip(p.dst_ip) for p in pkts), dtype=np.int64, count=n)
        sp = np.fromiter((p.sport for p in pkts), dtype=np.int64, count=n)
        dp = np.fromiter((p.dport for p in pkts), dtype=np.int64, count=n)
        return endpoint_keys(src, dst, sp, dp, self._me)

    def _novelty(self, pkts: list[Pkt], times: np.ndarray) -> np.ndarray:
        """True where at least `novelty_k` packets to or from endpoints outside the learned profile fall in the last `novelty_seconds`.
        During the first `learn_seconds` of traffic the profile is learned and nothing is flagged."""
        n = len(pkts)
        ip = self._ip
        if self._me is None:
            # The device's own address is the one in (nearly) every packet it sends or receives.
            for p in pkts[:500]:
                self._me_votes[p.src_ip] = self._me_votes.get(p.src_ip, 0) + 1
                self._me_votes[p.dst_ip] = self._me_votes.get(p.dst_ip, 0) + 1
            if sum(self._me_votes.values()) >= 400:
                self._me = ip(max(self._me_votes, key=self._me_votes.get))
            else:
                return np.zeros(n, dtype=bool)
        src = np.fromiter((ip(p.src_ip) for p in pkts), dtype=np.int64, count=n)
        dst = np.fromiter((ip(p.dst_ip) for p in pkts), dtype=np.int64, count=n)
        sp = np.fromiter((p.sport for p in pkts), dtype=np.int64, count=n)
        dp = np.fromiter((p.dport for p in pkts), dtype=np.int64, count=n)
        keys = endpoint_keys(src, dst, sp, dp, self._me)
        if self._t_first is None:
            self._t_first = float(times[0])
        learning = times < self._t_first + self.learn_seconds
        if learning.any():
            self.profile.update(keys[learning])
        novel = self.profile.novel(keys) & ~learning
        allnov = np.concatenate([self._nov_times, times[novel]])
        count = np.searchsorted(allnov, times, side="right") - np.searchsorted(allnov, times - self.novelty_seconds, side="right")
        self._nov_times = allnov[allnov > times[-1] - self.novelty_seconds]
        return count >= self.novelty_k

    def _calibrate(self, benign_errs: np.ndarray) -> None:
        """Per-device threshold from the recent errors of rows that passed as normal (only used in 'device' mode)."""
        if self.threshold_mode != "device" or len(benign_errs) == 0:
            return
        hist = getattr(self, "_errs", None)
        if hist is None:
            hist = self._errs = deque(maxlen=20000)
        hist.extend(benign_errs.tolist())
        if len(hist) >= 500:
            self.local_threshold = float(np.quantile(np.fromiter(hist, dtype=np.float64), self.q))

    def install(self, bundle: ModelBundle) -> int:
        """Hot-swap the model. Packets processed after this call are scored with the new weights."""
        if self.own_model:       # a device on its own model stays outside federation: shared models are never installed on it
            return self.scorer.version
        fresh = make_vote(bundle)
        if type(fresh) is not type(self.vote):
            self.vote = fresh
        elif isinstance(fresh, TimedVote):
            self.vote.window_rows, self.vote.seconds, self.vote.min_rows = fresh.window_rows, fresh.seconds, fresh.min_rows
        else:
            self.vote.window = fresh.window
        return self.scorer.swap(bundle)

    # ---------------------------------------------------------------- federated learning
    def _scale(self):
        return self.scorer.scale

    def ready(self, min_rows: int | None = None) -> bool:
        if self.own_model:
            return False
        return len(self.train_rows) >= (min_rows or self.min_rows) and len(self.val_rows) >= min(50, max(10, (min_rows or self.min_rows) // 10))

    key = None  # this device's signing key (bcfl_ids.signing.DeviceKey), only when the run is verified

    def sign_update(self, update: ClientUpdate, domain: str, round_no: int) -> None:
        """Sign the hash of this device's own update, for one round of one run."""
        from bcfl_ids.ledger import sha256_hex
        from bcfl_ids.signing import KIND_UPDATE
        from bcfl_ids.simulator import update_bytes

        if self.key is not None and update.device == self.device:
            digest = sha256_hex(update_bytes(update.delta))
            update.signature = self.key.sign(domain, KIND_UPDATE, round_no, self.device, digest)
            if getattr(self, "copies", None) is not None:
                from distributed.zkphase import keep_update

                keep_update(self.copies, self.device, round_no, digest, update.signature)
            self.signed_update = (round_no, update.delta.clone())   # what a zero-knowledge proof for this round is about

    signed_update = None
    copies = None   # folder for this device's own copies of what it hands in, which the re-check compares with the ledger

    def prove_update(self, announce: dict, payload: bytes, domain: str) -> dict | None:
        """Prove, from the update this device signed, what the coordinator announced (only when proofs are on)."""
        from distributed.zkphase import answer

        if self.key is None or self.signed_update is None or self.signed_update[0] != int(announce["round"]):
            return None
        reply = answer(self.signed_update[1].numpy(), announce, payload, self.key, domain, self.device, announce.get("prover", "snarkjs"))
        if self.copies is not None:
            from distributed.zkphase import keep_proofs

            keep_proofs(self.copies, reply)
        return reply

    def sign_report(self, report: dict, domain: str, round_no: int) -> bytes | None:
        """Sign this device's error statistics of a candidate model, which the threshold vote and the safety guard rest on."""
        from bcfl_ids.ledger import canonical_hash
        from bcfl_ids.signing import KIND_STATS

        return self.key.sign(domain, KIND_STATS, round_no, self.device, canonical_hash(report)) if self.key is not None else None

    def make_update(self, global_w: torch.Tensor, cfg: SimConfig, round_no: int) -> ClientUpdate:
        with self.lock:
            rows = np.stack(list(self.train_rows)).astype(np.float32)
        if self.max_update_rows and len(rows) > self.max_update_rows:
            # An update from one epoch grows with the number of rows (about n^0.7 measured), so devices with a lot of traffic send much larger updates
            # than quiet ones, and the gate's "too large" test (relative to the median update) rejected them although honest.
            # Training on at most this many rows per round keeps honest update sizes comparable; a cheater that ignores the cap is still caught as too large.
            pick = np.random.default_rng(cfg.seed * 1000 + round_no * 10 + self.device).choice(len(rows), self.max_update_rows, replace=False)
            rows = rows[np.sort(pick)]
        x = torch.from_numpy(self._scale().apply(rows))
        gen = torch.Generator().manual_seed(cfg.seed * 1000 + round_no * 10 + self.device)
        delta = local_train(Autoencoder(), global_w, x, cfg, gen)
        return ClientUpdate(self.device, delta, len(x))

    def drift_rate(self) -> float | None:
        """Share of this agent's held-back normal rows that the running model flags. About 1 to 3% when traffic is as it was at
        calibration; much higher when normal traffic has changed. Used to decide whether a federated round is needed at all."""
        with self.lock:
            rows = np.stack(list(self.val_rows)).astype(np.float32) if len(self.val_rows) >= 50 else None
        if rows is None:
            return None
        return float((self.scorer.errors(rows) > self.scorer.threshold).mean())

    def error_stats(self, weights: torch.Tensor) -> dict:
        """Error statistics of a candidate global model on this device's own held-back benign rows."""
        m = Autoencoder()
        load_flat(m, weights.clone())
        m.eval()
        with self.lock:
            rows = np.stack(list(self.val_rows)).astype(np.float32)
            alerted = np.stack(list(self.alert_rows)).astype(np.float32) if len(self.alert_rows) >= 30 else None
        s = client_error_stats(m, self._scale(), rows)
        if alerted is not None:
            # Attack-retention check: how does the candidate score the rows that raised alerts, relative to the model running now?
            # A ratio well below 1 means the candidate has started to treat that traffic as normal.
            cand_err = row_errors(m, self._scale().apply(alerted))
            cur_err = self.scorer.errors(alerted)
            s["alert_ratio"] = float(np.median(cand_err) / max(float(np.median(cur_err)), 1e-12))
            s["alert_n"] = int(len(alerted))
        return s
