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


def novelty_alert(times: np.ndarray, keys: np.ndarray, profile: EndpointProfile, k: int = 3, seconds: float = 5.0) -> np.ndarray:
    return windowed_count(times, profile.novel(keys), seconds) >= k
