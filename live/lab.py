"""Virtual IoT lab: nine device behaviours plus scripted attacks, as packet records with a ground-truth log.

This is a *simulated* lab: nothing is sent on any network. Every packet is a record (time, size, protocol, addresses,
ports) between made-up hosts in 192.168.50.0/24 and the documentation ranges 203.0.113.0/24 and 198.51.100.0/24.
Records can be written to a standard .pcap file (`write_pcap`) and read back by `live.pcapio.read_pcap`, so the
whole packet path (capture file -> extractor -> model) is exercised exactly as it would be on a real capture.

The attacks are behavioural analogues of the N-BaIoT families, written from their public descriptions (flood a victim
with SYN / ACK / UDP packets, probe random hosts on telnet ports, send junk text). They are not the malware.
"""
from __future__ import annotations

import socket
import struct
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from bcfl_ids.config import CLASSES

from .extractor import Pkt

TCP, UDP = 0, 1
GATEWAY = "192.168.50.1"
WARMUP = 60.0      # seconds at the start of a recording that are never used for rows
COOLDOWN = 10.0    # seconds after an attack that are dropped: feature windows still carry the attack


def ip_int(s: str) -> int:
    return struct.unpack("!I", socket.inet_aton(s))[0]


def ip_str(i: int) -> str:
    return socket.inet_ntoa(struct.pack("!I", int(i)))


def mac_of(ip: str) -> str:
    return "02:00:00:00:00:%02x" % int(ip.rsplit(".", 1)[1])


def device_ip(device: int) -> str:
    return f"192.168.50.{10 + device}"


def cloud_ip(device: int, k: int = 0) -> str:
    return f"203.0.113.{10 + device}" if k == 0 else f"198.51.100.{10 * k + device}"


# ------------------------------------------------------------------ packet batches

class Batch:
    """Columns of packets: time, size, protocol, src/dst address (ints), src/dst port."""

    __slots__ = ("t", "size", "proto", "src", "dst", "sport", "dport")

    def __init__(self, t, size, proto, src, dst, sport, dport):
        n = len(t)
        self.t = np.asarray(t, dtype=np.float64)
        self.size = np.asarray(size, dtype=np.int32)
        self.proto = np.broadcast_to(np.asarray(proto, dtype=np.int8), n).copy()
        self.src = np.broadcast_to(np.asarray(src, dtype=np.int64), n).copy()
        self.dst = np.broadcast_to(np.asarray(dst, dtype=np.int64), n).copy()
        self.sport = np.broadcast_to(np.asarray(sport, dtype=np.int32), n).copy()
        self.dport = np.broadcast_to(np.asarray(dport, dtype=np.int32), n).copy()

    def __len__(self) -> int:
        return len(self.t)

    @staticmethod
    def empty() -> "Batch":
        return Batch([], [], [], [], [], [], [])

    @staticmethod
    def concat(parts: list["Batch"]) -> "Batch":
        parts = [p for p in parts if len(p)]
        if not parts:
            return Batch.empty()
        b = Batch(*[np.concatenate([getattr(p, f) for p in parts]) for f in Batch.__slots__])
        order = np.argsort(b.t, kind="stable")
        return b.take(order)

    def take(self, idx) -> "Batch":
        return Batch(*[getattr(self, f)[idx] for f in Batch.__slots__])

    def to_pkts(self, lo: int = 0, hi: int | None = None) -> list[Pkt]:
        hi = len(self) if hi is None else hi
        names: dict[int, tuple[str, str]] = {}

        def nm(i: int):
            v = names.get(i)
            if v is None:
                s = ip_str(i)
                v = names[i] = (s, mac_of(s))
            return v

        out = []
        for k in range(lo, hi):
            (si, sm), (di, dm) = nm(int(self.src[k])), nm(int(self.dst[k]))
            out.append(Pkt(float(self.t[k]), float(self.size[k]), sm, dm, si, di, int(self.sport[k]), int(self.dport[k])))
        return out


def _flow(t, size, up, proto, local: str, remote: str, lport, rport) -> Batch:
    """Packets of one conversation between a device and a remote host; `up` marks device -> remote."""
    t, size, up = np.asarray(t, dtype=np.float64), np.asarray(size), np.asarray(up, dtype=bool)
    li, ri = ip_int(local), ip_int(remote)
    lport = np.broadcast_to(np.asarray(lport), t.shape)
    rport = np.broadcast_to(np.asarray(rport), t.shape)
    src = np.where(up, li, ri)
    dst = np.where(up, ri, li)
    return Batch(t, np.maximum(size, np.where(proto == UDP, 42, 54)), proto, src, dst, np.where(up, lport, rport), np.where(up, rport, lport))


# ------------------------------------------------------------------ benign behaviours

def heartbeat(rng, t0, t1, period, up_size, down_size, local, remote, port, proto=TCP, jitter=0.1) -> Batch:
    n = max(1, int((t1 - t0) / period * 1.3) + 2)
    gaps = np.clip(period * (1 + jitter * rng.standard_normal(n)), period * 0.3, None)
    t = t0 + rng.uniform(0, period) + np.cumsum(gaps)
    t = t[t < t1]
    lp = rng.integers(20000, 60000)
    up = _flow(t, up_size + rng.integers(-8, 9, len(t)), True, proto, local, remote, lp, port)
    dn = _flow(t + rng.uniform(0.01, 0.08, len(t)), down_size + rng.integers(-8, 9, len(t)), False, proto, local, remote, lp, port)
    return Batch.concat([up, dn])


def dns(rng, t0, t1, mean_gap, local) -> Batch:
    n = max(1, int((t1 - t0) / mean_gap * 1.6) + 3)
    t = t0 + np.cumsum(rng.exponential(mean_gap, n))
    t = t[t < t1]
    lp = rng.integers(30000, 60000, len(t))
    q = _flow(t, rng.integers(70, 90, len(t)), True, UDP, local, GATEWAY, lp, 53)
    a = _flow(t + rng.uniform(0.01, 0.06, len(t)), rng.integers(100, 220, len(t)), False, UDP, local, GATEWAY, lp, 53)
    return Batch.concat([q, a])


def ntp(rng, t0, t1, local) -> Batch:
    return heartbeat(rng, t0, t1, 512.0, 90, 90, local, GATEWAY, 123, UDP, jitter=0.2)


def _sizes(rng, n, big, small_frac):
    return np.where(rng.random(n) < small_frac, rng.integers(60, 200, n), np.clip(rng.normal(big, big * 0.12, n), 200, 1514)).astype(int)


def stream(rng, t0, t1, on_mean, off_mean, rate_on, big, local, remote, rport, proto=TCP, small_frac=0.2, off_rate=0.5, mod=lambda t: 1.0) -> Batch:
    """On/off media stream: during an ON period packets flow out at ~rate_on per second (scaled by mod(t))."""
    parts, t, on = [], t0 + rng.uniform(0, off_mean), bool(rng.random() < 0.5)
    lp = int(rng.integers(20000, 60000))
    while t < t1:
        dur = rng.exponential(on_mean if on else off_mean)
        end = min(t1, t + max(dur, 1.0))
        rate = (rate_on * mod(t)) if on else off_rate
        n = rng.poisson(rate * (end - t))
        if n:
            ts = np.sort(rng.uniform(t, end, n))
            up = rng.random(n) < (0.96 if on else 0.5)
            sz = np.where(up, _sizes(rng, n, big, small_frac), 66)
            parts.append(_flow(ts, sz, up, proto, local, remote, lp, rport))
        t, on = end, not on
    return Batch.concat(parts)


def bursts(rng, t0, t1, event_gap, burst_secs, rate, big, local, remote, rport, proto=TCP, mod=lambda t: 1.0) -> Batch:
    n_ev = max(1, int((t1 - t0) / event_gap * 1.6) + 3)
    starts = t0 + np.cumsum(rng.exponential(event_gap, n_ev))
    parts = []
    for s in starts[starts < t1]:
        d = max(1.0, rng.exponential(burst_secs))
        n = rng.poisson(rate * mod(s) * d)
        ts = np.sort(rng.uniform(s, min(t1, s + d), n))
        up = rng.random(n) < 0.93
        parts.append(_flow(ts, np.where(up, _sizes(rng, n, big, 0.05), 66), up, proto, local, remote, int(rng.integers(20000, 60000)), rport))
    return Batch.concat(parts)


def firmware(rng, t0, t1, mean_gap, local, remote) -> Batch:
    parts, t = [], t0 + rng.exponential(mean_gap)
    while t < t1:
        n = int(rng.integers(1200, 3000))
        ts = t + np.cumsum(rng.exponential(1 / 300.0, n))
        ack = (np.arange(n) % 2 == 1)
        parts.append(_flow(ts, np.where(ack, 66, 1514), ack, TCP, local, remote, int(rng.integers(20000, 60000)), 443))
        t += rng.exponential(mean_gap)
    return Batch.concat(parts)


def web_poll(rng, t0, t1, period, local, remote) -> Batch:
    n = max(1, int((t1 - t0) / period * 1.3) + 2)
    t = t0 + np.cumsum(np.clip(period * (1 + 0.3 * rng.standard_normal(n)), period * 0.2, None))
    t = t[t < t1]
    parts = []
    for x in t:
        k = int(rng.integers(1, 6))
        ts = x + np.cumsum(np.r_[0.0, rng.exponential(0.01, k)])
        lp = int(rng.integers(20000, 60000))
        parts.append(_flow(ts[:1], [300], True, TCP, local, remote, lp, 443))
        parts.append(_flow(ts[1:] + 0.03, np.full(k, 1400), False, TCP, local, remote, lp, 443))
    return Batch.concat(parts)


PROFILES = {
    1: "lab_doorbell", 2: "lab_thermostat", 3: "lab_plug", 4: "lab_baby_monitor", 5: "lab_camera_a",
    6: "lab_camera_b", 7: "lab_webcam", 8: "lab_camera_c", 9: "lab_hub",
}


def benign_chunk(device: int, rng, t0: float, t1: float, mod) -> Batch:
    """Normal traffic of one device over [t0, t1). `mod(t)` is a slow multiplier on the busy-ness of media streams."""
    me, cl, cdn = device_ip(device), cloud_ip(device), cloud_ip(device, 1)
    p = [dns(rng, t0, t1, 45.0 if device != 9 else 20.0, me), ntp(rng, t0, t1, me)]
    if device == 1:
        p += [heartbeat(rng, t0, t1, 20, 60, 60, me, cl, 8883), bursts(rng, t0, t1, 180, 8, 120, 1250, me, cl, 443, mod=mod), firmware(rng, t0, t1, 1800, me, cdn)]
    elif device == 2:
        p += [heartbeat(rng, t0, t1, 10, 120, 70, me, cl, 1883), web_poll(rng, t0, t1, 60, me, cdn)]
    elif device == 3:
        p += [heartbeat(rng, t0, t1, 15, 66, 66, me, cl, 5683, UDP)]
    elif device == 4:
        p += [stream(rng, t0, t1, 300, 60, 50, 200, me, cl, 5004, UDP, 0.05, 0.3, mod), heartbeat(rng, t0, t1, 30, 80, 80, me, cl, 8883)]
    elif device == 5:
        p += [stream(rng, t0, t1, 120, 90, 100, 1200, me, cl, 443, TCP, 0.15, 0.5, mod), heartbeat(rng, t0, t1, 20, 70, 70, me, cdn, 8883)]
    elif device == 6:
        p += [stream(rng, t0, t1, 60, 120, 140, 1100, me, cl, 5004, UDP, 0.1, 0.4, mod), heartbeat(rng, t0, t1, 10, 110, 70, me, cdn, 1883)]
    elif device == 7:
        p += [bursts(rng, t0, t1, 240, 30, 200, 1300, me, cl, 443, mod=mod), heartbeat(rng, t0, t1, 25, 70, 70, me, cdn, 8883)]
    elif device == 8:
        p += [stream(rng, t0, t1, 600, 30, 90, 650, me, cl, 554, TCP, 0.25, 0.8, mod), heartbeat(rng, t0, t1, 30, 90, 90, me, cdn, 8883)]
    else:
        p += [heartbeat(rng, t0, t1, 7, 100, 70, me, cl, 1883), heartbeat(rng, t0, t1, 9, 110, 70, me, cdn, 1883), heartbeat(rng, t0, t1, 12, 90, 70, me, cloud_ip(device, 2), 8883), web_poll(rng, t0, t1, 30, me, cdn)]
    return Batch.concat(p)


def benign(device: int, seed: int, t_start: float, t_end: float, window: float = 120.0) -> Batch:
    """Normal traffic over [t_start, t_end). A slow log-normal factor, new every `window` seconds, scales how busy
    the media streams are, so the benign data is not one fixed pattern."""
    rng = np.random.default_rng(seed * 1000 + device)
    mods = np.exp(rng.normal(0, 0.35, int((t_end - t_start) / window) + 2))
    return benign_chunk(device, rng, t_start, t_end, lambda t: float(mods[min(int((t - t_start) // window), len(mods) - 1)]))


# ------------------------------------------------------------------ attacks

def _poisson_times(rng, t0, dur, rate):
    n = rng.poisson(max(rate, 0.0) * dur)
    return np.sort(rng.uniform(t0, t0 + dur, n))


def attack(kind: str, device: int, rng, t0: float, dur: float, intensity: float = 1.0) -> Batch:
    """Attack traffic from one infected device. `intensity` scales the packet rate (1.0 is the nominal rate)."""
    me = device_ip(device)
    victim = f"192.168.50.{int(rng.integers(100, 121))}"
    host = lambda: ip_int(f"192.168.50.{int(rng.integers(2, 251))}")
    if kind == "mirai_syn":
        t = _poisson_times(rng, t0, dur, 300 * intensity)
        return _flow(t, np.full(len(t), 60), True, TCP, me, victim, rng.integers(1024, 65535, len(t)), 80)
    if kind == "mirai_ack":
        t = _poisson_times(rng, t0, dur, 250 * intensity)
        return _flow(t, 54 + rng.integers(0, 512, len(t)), True, TCP, me, victim, rng.integers(1024, 65535, len(t)), 80)
    if kind == "mirai_udp":
        t = _poisson_times(rng, t0, dur, 250 * intensity)
        return _flow(t, 42 + rng.integers(1, 1400, len(t)), True, UDP, me, victim, rng.integers(1024, 65535, len(t)), rng.integers(1, 65535, len(t)))
    if kind == "mirai_udpplain":
        t = _poisson_times(rng, t0, dur, 500 * intensity)
        return _flow(t, np.full(len(t), 554), True, UDP, me, victim, 40000, 53)
    if kind in ("mirai_scan", "gafgyt_scan"):
        rate = (100 if kind == "mirai_scan" else 25) * intensity
        t = _poisson_times(rng, t0, dur, rate)
        dsts = np.array([host() for _ in range(len(t))], dtype=np.int64)
        ports = rng.choice([23, 2323] if kind == "mirai_scan" else [23], len(t))
        return Batch(t, np.full(len(t), 60), TCP, ip_int(me), dsts, rng.integers(1024, 65535, len(t)), ports)
    if kind == "gafgyt_junk":
        t = _poisson_times(rng, t0, dur, 120 * intensity)
        return _flow(t, 54 + rng.integers(5, 60, len(t)), True, TCP, me, victim, 41000, 31337)
    if kind == "gafgyt_tcp":
        t = _poisson_times(rng, t0, dur, 200 * intensity)
        return _flow(t, 54 + rng.integers(0, 1024, len(t)), True, TCP, me, victim, rng.integers(1024, 65535, len(t)), rng.integers(1, 65535, len(t)))
    if kind == "gafgyt_udp":
        t = _poisson_times(rng, t0, dur, 200 * intensity)
        return _flow(t, 42 + rng.integers(0, 1024, len(t)), True, UDP, me, victim, rng.integers(1024, 65535, len(t)), rng.integers(1, 65535, len(t)))
    if kind == "gafgyt_combo":
        k = ("gafgyt_junk", "gafgyt_tcp", "gafgyt_udp", "gafgyt_scan")
        step, parts, t = max(dur / 8, 0.5), [], t0
        for i in range(8):
            parts.append(attack(k[i % 4], device, rng, t, min(step, t0 + dur - t), intensity))
            t += step
        return Batch.concat(parts)
    raise ValueError(f"unknown attack {kind}")


ATTACK_KINDS = CLASSES[1:]


# ------------------------------------------------------------------ recordings

@dataclass
class Segment:
    kind: str
    start: float
    end: float
    intensity: float
    variant: str = "normal"  # normal | stealth


@dataclass
class Recording:
    device: int
    seed: int
    duration: float
    packets: Batch
    segments: list[Segment] = field(default_factory=list)
    splits: dict = field(default_factory=dict)   # name -> (t_start, t_end)


def schedule(device: int, seed: int, duration: float) -> tuple[list[Segment], dict]:
    """Where attacks go. Train and validation get a few short ones (only a malicious client ever trains on them); the test
    window gets every family at nominal intensity twice, then every family again at stealth intensity."""
    rng = np.random.default_rng(seed * 7919 + device)
    T = duration
    splits = {"train": (WARMUP, 0.68 * T), "val": (0.70 * T, 0.78 * T), "test": (0.80 * T, T)}
    stealth_start = splits["test"][0] + 1240.0   # after two nominal rounds of 10 families (10 x 60 s each)
    segs: list[Segment] = []

    def place(kinds, t0, t1, dur, gap, variant, lo, hi):
        kinds = list(rng.permutation(kinds))
        t = t0
        for k in kinds:
            if t + dur > t1:
                break
            segs.append(Segment(k, t, t + dur, float(rng.uniform(lo, hi)), variant))
            t += dur + COOLDOWN + gap

    place(ATTACK_KINDS, splits["train"][0] + 60, splits["train"][1] - 30, 10.0, 25.0, "normal", 0.5, 1.5)
    place(ATTACK_KINDS, splits["val"][0] + 20, splits["val"][1] - 10, 6.0, 40.0, "normal", 0.5, 1.5)
    place(ATTACK_KINDS, splits["test"][0] + 20, stealth_start - 20, 20.0, 30.0, "normal", 0.5, 1.5)
    place(ATTACK_KINDS, splits["test"][0] + 20 + 10 * 60.0, stealth_start - 20, 20.0, 30.0, "normal", 0.5, 1.5)
    place(ATTACK_KINDS, stealth_start, T - 5, 30.0, 30.0, "stealth", 0.03, 0.08)
    splits["test"] = (splits["test"][0], stealth_start - 10)
    splits["stealth"] = (stealth_start - 10, T)
    return segs, splits


def record(device: int, seed: int = 0, duration: float = 12000.0) -> Recording:
    segs, splits = schedule(device, seed, duration)
    rng = np.random.default_rng(seed * 104729 + device)
    parts = [benign(device, seed, 0.0, duration)]
    for s in segs:
        parts.append(attack(s.kind, device, rng, s.start, s.end - s.start, s.intensity))
    return Recording(device, seed, duration, Batch.concat(parts), segs, splits)


def row_labels(rec: Recording, times: np.ndarray) -> np.ndarray:
    """Per-packet label: 0 benign, family index inside that attack's window, -1 for rows that must be dropped
    (warm-up, and the cool-down after an attack during which feature windows still carry it)."""
    y = np.zeros(len(times), dtype=np.int16)
    y[times < WARMUP] = -1
    for s in rec.segments:
        k = CLASSES.index(s.kind)
        y[(times >= s.start) & (times < s.end)] = k
        y[(times >= s.end) & (times < s.end + COOLDOWN)] = -1
    return y


# ------------------------------------------------------------------ pcap files

def write_pcap(batch: Batch, path: str | Path, lo: int = 0, hi: int | None = None) -> int:
    """Write packets as an Ethernet / IPv4 / TCP-or-UDP capture (zero-filled payloads, checksums left at zero)."""
    hi = len(batch) if hi is None else hi
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    macs: dict[int, bytes] = {}

    def mac(i: int) -> bytes:
        v = macs.get(i)
        if v is None:
            v = macs[i] = bytes.fromhex("020000000000"[:10] + "%02x" % (i & 0xFF))
        return v

    with open(path, "wb") as f:
        f.write(struct.pack("<IHHiIII", 0xA1B2C3D4, 2, 4, 0, 0, 65535, 1))
        for k in range(lo, hi):
            size, proto = int(batch.size[k]), int(batch.proto[k])
            src, dst = int(batch.src[k]), int(batch.dst[k])
            l4 = 20 if proto == TCP else 8
            size = max(size, 14 + 20 + l4)
            ip_len = size - 14
            ip = struct.pack("!BBHHHBBHII", 0x45, 0, ip_len, 0, 0, 64, 6 if proto == TCP else 17, 0, src, dst)
            if proto == TCP:
                tp = struct.pack("!HHIIBBHHH", int(batch.sport[k]), int(batch.dport[k]), 0, 0, 0x50, 0x02, 8192, 0, 0)
            else:
                tp = struct.pack("!HHHH", int(batch.sport[k]), int(batch.dport[k]), ip_len - 20, 0)
            frame = mac(dst) + mac(src) + b"\x08\x00" + ip + tp
            frame += b"\x00" * (size - len(frame))
            t = float(batch.t[k])
            f.write(struct.pack("<IIII", int(t), int((t - int(t)) * 1e6), len(frame), len(frame)))
            f.write(frame)
    return hi - lo
