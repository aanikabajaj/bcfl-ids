"""A second detection signal, independent of the autoencoder: has this device started talking to a place it never talked to?

Each device learns, from its own normal training traffic, the set of remote endpoints it uses (remote address + remote port). A packet
to or from an endpoint outside that set is "novel". An alert is raised when at least `k` novel packets fall within the last `seconds`.
Floods, scans and "junk" traffic aimed at a victim, a random host or an unused port are novel by construction, even at a packet
rate too low to move the autoencoder's 115 statistics, which are dominated by the device's normal traffic.

Limits (measured in docs/FIXES_AFTER_SOAK.md and docs/LOW_RATE_ATTACKS.md):
  * an attack that stays inside endpoints the device already uses (same server, same port) is invisible to this signal;
  * a device whose normal traffic keeps reaching new endpoints (browsing, CDNs) would need a longer profile or a higher k.
"""
from __future__ import annotations

import numpy as np


def endpoint_keys(src: np.ndarray, dst: np.ndarray, sport: np.ndarray, dport: np.ndarray, me: int) -> np.ndarray:
    """One integer per packet: the remote endpoint (address, port) as seen from the device. `src`/`dst` are address integers."""
    out = src == me
    remote = np.where(out, dst, src).astype(np.int64)
    port = np.where(out, dport, sport).astype(np.int64)
    return remote * 65536 + port


class EndpointProfile:
    def __init__(self, min_count: int = 1) -> None:
        self.min_count = min_count
        self.known = np.empty(0, dtype=np.int64)

    def fit(self, keys: np.ndarray) -> "EndpointProfile":
        u, c = np.unique(keys, return_counts=True)
        self.known = u[c >= self.min_count]
        return self

    def update(self, keys: np.ndarray) -> None:
        self.known = np.union1d(self.known, np.unique(keys))

    def novel(self, keys: np.ndarray) -> np.ndarray:
        return ~np.isin(keys, self.known)


def windowed_count(times: np.ndarray, flags: np.ndarray, seconds: float) -> np.ndarray:
    """For every packet, how many flagged packets fall in the last `seconds` (including itself)."""
    cs = np.concatenate([[0], np.cumsum(flags.astype(np.int64))])
    idx = np.arange(len(flags))
    start = np.searchsorted(times, times - seconds, side="right")
    return cs[idx + 1] - cs[start]


class NewServerVote:
    """Alert on traffic to unfamiliar endpoints that the model flags, however much other traffic the device has (docs/SLOW_ATTACKER.md).

    The share-of-rows votes miss a sparse attacker on a busy device because its own rows outnumber the attacker's. This one looks only at rows to
    endpoints the device did not use while learning: it alerts when, in the last `seconds`, more than half of them are flagged and at least
    `minimum` are. The minimum is learned per device: endpoints from the first half of the learning period, then `factor` times the `quantile` of
    the flagged unfamiliar rows per window in the second half (never below `floor`). A device that normally reaches new servers (browsing) learns a
    high minimum, which keeps the vote quiet there and also means it adds little there. Rows under the model's own alert are not learned from.
    """

    def __init__(self, seconds: float = 10.0, learn_seconds: float = 600.0, quantile: float = 0.8, factor: float = 3.0, floor: int = 10) -> None:
        if seconds <= 0 or learn_seconds <= 0 or not 0 <= quantile <= 1 or factor <= 0 or floor < 1:
            raise ValueError("bad new-server vote settings")
        self.seconds, self.learn_seconds, self.quantile, self.factor, self.floor = seconds, learn_seconds, quantile, factor, floor
        self.minimum: int | None = None          # set when learning ends
        self.known = np.empty(0, dtype=np.int64)
        self._t0: float | None = None
        self._learn: list = []                    # (times, keys, flags, quiet) of the learning period
        self._times = np.empty(0)
        self._novel = np.empty(0, dtype=bool)
        self._hit = np.empty(0, dtype=bool)

    def _finish_learning(self) -> None:
        t, key, flag, quiet = (np.concatenate(c) for c in zip(*self._learn))
        half = self._t0 + self.learn_seconds / 2
        early = np.unique(key[(t < half) & quiet])
        hits = windowed_count(t, ~np.isin(key, early) & flag & quiet, self.seconds)[(t >= half) & quiet]
        self.minimum = max(self.floor, int(np.ceil(self.factor * (np.quantile(hits, self.quantile) if len(hits) else 0.0))))
        self.known = np.union1d(self.known, key[quiet])
        self._learn = []

    def accept(self, keys: np.ndarray) -> None:
        """Endpoints an operator has confirmed as normal for this device."""
        self.known = np.union1d(self.known, np.asarray(keys, dtype=np.int64))

    def push(self, times: np.ndarray, keys: np.ndarray, flags: np.ndarray, quiet: np.ndarray) -> np.ndarray:
        """Rows in time order; `quiet` is False where the model's own vote already alerts. Returns True where this vote alerts."""
        n = len(times)
        out = np.zeros(n, dtype=bool)
        if n == 0:
            return out
        if self._t0 is None:
            self._t0 = float(times[0])
        first = 0
        if self.minimum is None:
            first = int(np.searchsorted(times, self._t0 + self.learn_seconds, side="left"))
            if first:
                self._learn.append((times[:first].copy(), keys[:first].copy(), flags[:first].copy(), quiet[:first].copy()))
            if first == n:
                return out
            if not self._learn:                  # no traffic at all while learning
                self._learn.append((times[:0], keys[:0], flags[:0], quiet[:0]))
            self._finish_learning()
        t = np.concatenate([self._times, times[first:]])
        novel = np.concatenate([self._novel, ~np.isin(keys[first:], self.known)])
        hit = np.concatenate([self._hit, novel[len(self._hit):] & flags[first:]])
        count, hits = windowed_count(t, novel, self.seconds), windowed_count(t, hit, self.seconds)
        out[first:] = ((hits >= self.minimum) & (hits * 2 > count))[len(self._times):]
        keep = t > t[-1] - self.seconds
        self._times, self._novel, self._hit = t[keep], novel[keep], hit[keep]
        return out


def novelty_alert(times: np.ndarray, keys: np.ndarray, profile: EndpointProfile, k: int = 3, seconds: float = 5.0) -> np.ndarray:
    return windowed_count(times, profile.novel(keys), seconds) >= k
