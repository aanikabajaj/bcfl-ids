"""Packet sources for an edge agent. Both give `pop(until_t) -> (packets, labels)` in capture order.

RecordedSource replays one device of a lab recording (deterministic, so results are repeatable).
EndlessSource generates lab traffic on the fly, forever, with random attacks at random times: used for the soak test.
Labels are ground truth from the lab's schedule: 0 normal, a family index inside an attack window, -1 in the cool-down.
"""
from __future__ import annotations

import numpy as np

from bcfl_ids.config import CLASSES

from . import lab
from .extractor import Pkt


class RecordedSource:
    def __init__(self, device: int, seed: int = 0, duration: float = 12000.0, start: float | None = None, end: float | None = None) -> None:
        self.device = device
        self.rec = lab.record(device, seed, duration)
        self.batch = self.rec.packets
        self.labels = lab.row_labels(self.rec, self.batch.t)
        self.i = int(np.searchsorted(self.batch.t, start)) if start is not None else 0
        self.stop = int(np.searchsorted(self.batch.t, end)) if end is not None else len(self.batch)
        self.segments = self.rec.segments

    def pop(self, until: float) -> tuple[list[Pkt], np.ndarray]:
        j = min(int(np.searchsorted(self.batch.t, until)), self.stop)
        pkts = self.batch.to_pkts(self.i, j) if j > self.i else []
        y = self.labels[self.i : j]
        self.i = max(self.i, j)
        return pkts, y

    @property
    def done(self) -> bool:
        return self.i >= self.stop


def vary_batch(b: "lab.Batch", rng, rate: float = 1.0, size: float = 1.0) -> "lab.Batch":
    """A different installation of the same device: `rate` times as many packets (below 1 thins them out, above 1 adds jittered copies,
    as a busier or quieter user would) and packet sizes multiplied by `size` (a different firmware or codec), clipped to 40..1500 bytes."""
    if len(b) == 0:
        return b
    if rate != 1.0:
        whole = int(np.floor(rate))
        reps = whole + (rng.random(len(b)) < rate - whole).astype(np.int64)
        idx = np.repeat(np.arange(len(b)), reps)
        first = np.concatenate([[True], idx[1:] != idx[:-1]])        # the first copy keeps its time, later copies are jittered
        out = b.take(idx)
        out.t = out.t + np.where(first, 0.0, rng.exponential(0.02, len(idx)))
        order = np.argsort(out.t, kind="stable")
        b = out.take(order)
    if size != 1.0:
        b.size = np.clip(b.size * size, 40, 1500).astype(np.int32)
    return b


STEADY = -2   # label of the steady attacker's packets (-1 is the cool-down after an attack)


class EndlessSource:
    """Chunks of `chunk` seconds: normal traffic plus, in most chunks, one attack of a random family and strength."""

    def __init__(self, device: int, seed: int = 0, chunk: float = 300.0, attack_prob: float = 0.6, t0: float = 0.0,
                 drift_at: float | None = None, drift_gain: float = 1.0, drift_size: float = 1.0, drift_kind: str = "", drift_strength: float = 1.0,
                 churn: int = 0, churn_style: str = "uniform", churn_session: float = 0.0, steady: float = 0.0, steady_from: float = 0.0) -> None:
        self.churn_session = churn_session   # > 0: each chunk's churn exchanges all start within one stretch of this many seconds (browsing in sessions)
        # steady > 0: an attacker that, from `steady_from` stream seconds on, opens `steady` short upload exchanges per minute, evenly spaced, each
        # with a new endpoint. Its packets are labelled STEADY: not one of the attack classes, so the usual detection figures leave them out.
        self.steady, self.steady_from = steady, steady_from
        self.steady_rng = np.random.default_rng([seed, device, 4099])   # its own generator, so the other traffic is the same with and without it
        self.churn = churn   # normal traffic that keeps reaching new endpoints (browsing / CDN): this many short exchanges per chunk, to a pool of 300 servers
        if churn_style not in ("uniform", "varied"):
            raise ValueError(f"unknown churn style {churn_style}")
        self.churn_style = churn_style   # uniform: every exchange has one shape (300 up, 900 down, TCP 443); varied: see _exchange
        self.drift_strength = drift_strength   # scales the drift kinds: higher = a bigger change
        self.drift_kind = drift_kind   # "" or new_service / timing / stream_boost, see _drift
        self.drift_size = drift_size   # packet sizes of normal traffic are multiplied by this after the drift (clipped to 40..1500 bytes)
        self.device, self.seed, self.chunk, self.attack_prob = device, seed, chunk, attack_prob
        # Concept drift for experiments: from `drift_at` stream seconds on, normal traffic carries `drift_gain` times as many packets
        # (extra packets are jittered copies), as when a device's usage changes. Attack traffic is not changed.
        self.drift_at, self.drift_gain = drift_at, drift_gain
        self.rng = np.random.default_rng(seed * 31 + device)
        self.t_next = t0
        self.pkts: list[Pkt] = []
        self.y = np.empty(0, dtype=np.int16)
        self.pos = 0
        self.segments: list[dict] = []
        self.n_chunks = 0

    def _drift(self, normal: "lab.Batch", a: float, b: float) -> "lab.Batch":
        """Lasting changes to what the device does normally (not attacks), the kind a firmware update or a new way of using it causes:

        new_service   a new periodic conversation with a server it never used (a cloud feature switched on): 500-byte requests every 2 s
        timing        everything it does runs 2.5x faster (shorter timers): the same behaviour, compressed in time
        stream_boost  heavy media streaming that was not there before (video turned on)
        """
        me, k = lab.device_ip(self.device), self.drift_kind
        if k == "new_service":
            extra = lab.heartbeat(self.rng, a, b, 2.0 / self.drift_strength, 500, 450, me, lab.cloud_ip(self.device, 3), 8443)
            return lab.Batch.concat([normal, extra])
        if k == "timing":
            fac = 0.4 ** self.drift_strength
            span = (b - a) / fac
            long = lab.benign(self.device, self.seed * 977 + self.n_chunks, a, a + span)
            long.t = a + (long.t - a) * fac
            return long
        if k == "stream_boost":
            extra = lab.stream(self.rng, a, b, 60.0, 8.0, 90.0, 1200, me, lab.cloud_ip(self.device, 3), 443)
            return lab.Batch.concat([normal, extra])
        raise ValueError(f"unknown drift kind {k}")

    def _exchange(self, t: float, me, srv: str) -> "lab.Batch":
        """One short normal exchange with a churn server."""
        if self.churn_style == "uniform":
            return lab.heartbeat(self.rng, t, t + 4.0, 0.5, 300, 900, me, srv, 443)
        # varied: duration, packet spacing, both packet sizes and port are drawn afresh for every exchange. The port is not tied
        # to the server, so (address, port) endpoints almost never repeat: the hardest case for the endpoint check.
        r = self.rng
        dur = float(r.uniform(1.0, 6.0))
        period = float(np.exp(r.uniform(np.log(0.1), np.log(1.5))))
        up, down = (int(np.exp(r.uniform(np.log(70), np.log(1400)))) for _ in range(2))
        port = int(r.choice([80, 443, 993, 1883, 5228, 8080, 8443, 8883])) if r.random() < 0.7 else int(r.integers(1024, 65000))
        return lab.heartbeat(r, t, t + dur, period, up, down, me, srv, port)   # packets reach the extractor without a protocol field

    def change_now(self, t: float, strength: float = 10.0) -> None:
        """Start the new_service change at stream time `t` (the live page's button): it is added to what is left of the chunk already
        generated and to every later one."""
        self.drift_at, self.drift_kind, self.drift_strength = float(t), "new_service", strength
        if self.pos >= len(self.pkts) or self.t_next <= t:
            return                              # nothing generated beyond t yet: the next chunk picks it up
        me = lab.device_ip(self.device)
        extra = lab.heartbeat(self.rng, t, self.t_next, 2.0 / strength, 500, 450, me, lab.cloud_ip(self.device, 3), 8443).to_pkts()
        rest = list(zip(self.pkts[self.pos :], self.y[self.pos :])) + [(p, 0) for p in extra]
        rest.sort(key=lambda r: r[0].t)
        self.pkts = [p for p, _ in rest]
        self.y, self.pos = np.array([k for _, k in rest], dtype=np.int16), 0

    def _fill(self) -> None:
        a, b = self.t_next, self.t_next + self.chunk
        normal = lab.benign(self.device, self.seed * 977 + self.n_chunks, a, b)
        if self.drift_at is not None and a >= self.drift_at and len(normal):
            if self.drift_kind:
                normal = self._drift(normal, a, b)
            normal = vary_batch(normal, self.rng, self.drift_gain, self.drift_size)
        if self.churn:
            me = lab.device_ip(self.device)
            first, last = a, b - 6.0
            if self.churn_session > 0.0:
                first = float(self.rng.uniform(a, max(a, last - self.churn_session)))
                last = min(last, first + self.churn_session)
            for _ in range(int(self.churn)):
                t = float(self.rng.uniform(first, last))
                srv = f"198.18.{int(self.rng.integers(0, 2))}.{int(self.rng.integers(1, 151))}"
                normal = lab.Batch.concat([normal, self._exchange(t, me, srv)])
        parts = [normal]
        if self.steady > 0.0:
            me, r, gap = lab.device_ip(self.device), self.steady_rng, 60.0 / self.steady
            for t in np.arange(max(a, self.steady_from), b - 3.0, gap):
                srv = f"198.19.{int(r.integers(0, 256))}.{int(r.integers(1, 255))}"
                parts.append(lab.heartbeat(r, float(t), float(t) + 2.0, 0.25, 1200, 100, me, srv, int(r.integers(1024, 65000))))
        segs = []
        if self.rng.random() < self.attack_prob:
            kind = str(self.rng.choice(lab.ATTACK_KINDS))
            dur, inten = min(float(self.rng.uniform(15, 40)), 0.4 * self.chunk), float(self.rng.uniform(0.5, 1.5))
            start = float(self.rng.uniform(a + 0.1 * self.chunk, b - dur - lab.COOLDOWN - 0.05 * self.chunk))
            parts.append(lab.attack(kind, self.device, self.rng, start, dur, inten))
            segs.append(lab.Segment(kind, start, start + dur, inten))
        batch = lab.Batch.concat(parts)
        y = np.zeros(len(batch), dtype=np.int16)
        for s in segs:
            k = CLASSES.index(s.kind)
            y[(batch.t >= s.start) & (batch.t < s.end)] = k
            y[(batch.t >= s.end) & (batch.t < s.end + lab.COOLDOWN)] = -1
        if self.steady > 0.0:
            net = lab.ip_int("198.19.0.0")
            y[((batch.dst & 0xFFFF0000) == net) | ((batch.src & 0xFFFF0000) == net)] = STEADY
        self.segments.extend({"kind": s.kind, "start": s.start, "end": s.end, "intensity": s.intensity} for s in segs)
        self.segments = self.segments[-20:]
        self.pkts, self.y, self.pos = batch.to_pkts(), y, 0
        self.t_next = b
        self.n_chunks += 1

    def pop(self, until: float) -> tuple[list[Pkt], np.ndarray]:
        out, ys = [], []
        while True:
            if self.pos >= len(self.pkts):
                if self.t_next > until:
                    break
                self._fill()
                continue
            j = self.pos
            while j < len(self.pkts) and self.pkts[j].t < until:
                j += 1
            out.extend(self.pkts[self.pos : j]); ys.append(self.y[self.pos : j])
            self.pos = j
            if self.pos < len(self.pkts) or self.t_next > until:
                break
        return out, (np.concatenate(ys) if ys else np.empty(0, dtype=np.int16))

    done = False
