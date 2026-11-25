"""Incremental damped-window feature extractor: packets in, the 115 N-BaIoT / Kitsune-style features out.

Five decay rates (L = 5, 3, 1, 0.1, 0.01 per second) over five streams:

    MI_dir  (source MAC, source IP)         packet size            weight, mean, variance
    H       source IP                       packet size            weight, mean, variance
    HH      (source IP, destination IP)     packet size            weight, mean, std, magnitude, radius, covariance, pcc
    HH_jit  (source IP, destination IP)     inter-arrival time     weight, mean, variance
    HpHp    (src IP:port, dst IP:port)      packet size            weight, mean, std, magnitude, radius, covariance, pcc

Statistics decay exponentially: every stored sum is multiplied by 2^(-L * dt) before a new packet is added,
so the features describe recent traffic and cost O(1) per packet.

IMPORTANT: this follows the published construction of these features, written from its description. The
dataset ships no raw packets, so its output cannot be compared with the 2018 extractor packet for packet.
Treat it as self-consistent: train and test the detector on features produced by this same code.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

WINDOWS = (5, 3, 1, 0.1, 0.01)
STATS_1D = ("weight", "mean", "variance")
STATS_2D = ("weight", "mean", "std", "magnitude", "radius", "covariance", "pcc")
STREAMS = (("MI_dir", STATS_1D), ("H", STATS_1D), ("HH", STATS_2D), ("HH_jit", STATS_1D), ("HpHp", STATS_2D))


def feature_names() -> list[str]:
    return [f"{s}_L{l:g}_{st}" for s, stats in STREAMS for l in WINDOWS for st in stats]


NAMES = feature_names()
NUM_FEATURES = len(NAMES)  # 115


@dataclass(slots=True)
class Pkt:
    t: float          # seconds
    size: float       # bytes on the wire
    src_mac: str
    dst_mac: str
    src_ip: str
    dst_ip: str
    sport: int = 0
    dport: int = 0


class IncStat:
    """Damped weight, linear sum and sum of squares of one value stream."""

    __slots__ = ("lam", "w", "ls", "ss", "t", "res")

    def __init__(self, lam: float, t: float) -> None:
        self.lam, self.w, self.ls, self.ss, self.t, self.res = lam, 1e-20, 0.0, 0.0, t, 0.0

    def decay(self, t: float) -> None:
        dt = t - self.t
        if dt > 0:
            f = 2.0 ** (-self.lam * dt)
            self.w *= f; self.ls *= f; self.ss *= f
            if self.w < 1e-20:   # a long silence must not underflow the weight to zero: mean = ls / w divides by it
                self.w = 1e-20
            self.t = t

    def add(self, v: float, t: float) -> None:
        self.decay(t)
        self.w += 1.0; self.ls += v; self.ss += v * v

    @property
    def mean(self) -> float:
        return self.ls / self.w

    @property
    def var(self) -> float:
        return abs(self.ss / self.w - (self.ls / self.w) ** 2)

    @property
    def std(self) -> float:
        return math.sqrt(self.var)


class Pair:
    """Two opposite directions of one conversation plus their damped residual cross-sum."""

    __slots__ = ("a", "b", "sr", "t")

    def __init__(self, lam: float, t: float) -> None:
        self.a, self.b, self.sr, self.t = IncStat(lam, t), IncStat(lam, t), 0.0, t

    def update(self, forward: bool, v: float, t: float) -> None:
        me, other = (self.a, self.b) if forward else (self.b, self.a)
        dt = t - self.t
        if dt > 0:
            self.sr *= 2.0 ** (-me.lam * dt)
            self.t = t
        me.add(v, t)
        other.decay(t)
        me.res = v - me.mean
        self.sr += me.res * other.res

    def features(self, forward: bool) -> list[float]:
        me, other = (self.a, self.b) if forward else (self.b, self.a)
        wsum = me.w + other.w
        cov = self.sr / wsum
        sd = me.std * other.std
        return [me.w, me.mean, me.std, math.hypot(me.mean, other.mean), math.sqrt(me.var + other.var), cov, cov / sd if sd > 1e-12 else 0.0]


class FeatureExtractor:
    """Feed packets in capture order with `update(pkt)`; it returns that packet's 115 features."""

    def __init__(self, idle_seconds: float = 900.0, clean_every: int = 20000, max_entries: int = 100_000) -> None:
        self.max_entries = max_entries
        self.mi: dict = {}
        self.h: dict = {}
        self.hh: dict = {}
        self.jit: dict = {}
        self.hphp: dict = {}
        self.last_seen: dict = {}
        # A flood or scan with random source ports creates a new conversation per packet. Without eviction the tables grow
        # for ever (found in a soak test: about 15 MB a minute). A conversation silent for `idle_seconds` has decayed to
        # 2^(-0.01 * 900) = 0.2% in the slowest window, so dropping it changes the features by less than that.
        self.idle_seconds, self.clean_every, self._since_clean = idle_seconds, clean_every, 0

    def _evict(self, now: float) -> None:
        cut = now - self.idle_seconds
        for table in (self.mi, self.h, self.hh, self.jit, self.hphp):
            for k in [k for k, row in table.items() if row[0].t < cut]:
                del table[k]
            if len(table) > self.max_entries:       # a flood longer than idle_seconds: keep the most recently active conversations
                for k in sorted(table, key=lambda k: table[k][0].t)[: len(table) - self.max_entries]:
                    del table[k]
        self.last_seen = {k: v for k, v in self.last_seen.items() if v >= cut}

    def size(self) -> int:
        return len(self.mi) + len(self.h) + len(self.hh) + len(self.jit) + len(self.hphp) + len(self.last_seen)

    def _inc(self, table: dict, key, v: float, t: float, out: list) -> None:
        row = table.get(key)
        if row is None:
            row = table[key] = [IncStat(l, t) for l in WINDOWS]
        for s in row:
            s.add(v, t)
            out.extend((s.w, s.mean, s.var))

    def _pair(self, table: dict, a, b, v: float, t: float, out: list) -> None:
        forward = (a, b) <= (b, a)  # canonical order so both directions share one Pair
        key = (a, b) if forward else (b, a)
        row = table.get(key)
        if row is None:
            row = table[key] = [Pair(l, t) for l in WINDOWS]
        for p in row:
            p.update(forward, v, t)
            out.extend(p.features(forward))

    def update(self, p: Pkt) -> np.ndarray:
        t, size = p.t, p.size
        self._since_clean += 1
        if self._since_clean >= self.clean_every:
            self._since_clean = 0
            self._evict(t)
        mi, h, hh, jit, hphp = [], [], [], [], []
        self._inc(self.mi, (p.src_mac, p.src_ip), size, t, mi)
        self._inc(self.h, p.src_ip, size, t, h)
        self._pair(self.hh, p.src_ip, p.dst_ip, size, t, hh)
        key = (p.src_ip, p.dst_ip)
        j = t - self.last_seen[key] if key in self.last_seen else 0.0
        self.last_seen[key] = t
        self._inc(self.jit, key, j, t, jit)
        self._pair(self.hphp, (p.src_ip, p.sport), (p.dst_ip, p.dport), size, t, hphp)
        # Each list holds the windows in order with their stats, which is the dataset's column order.
        return np.asarray(mi + h + hh + jit + hphp, dtype=np.float64)

    def process(self, packets) -> np.ndarray:
        return np.stack([self.update(p) for p in packets]) if packets else np.empty((0, NUM_FEATURES))
