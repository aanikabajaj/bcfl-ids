"""Small bridge from real_device/ (capture, own-model agents) into the live dashboard (live/real_engine.py).

Kept separate from real_device/ itself so real_device stays a standalone, runnable toolkit (see its README) with no
import of live.real_engine; this module is the only place that imports both ways.
"""
from __future__ import annotations

import json
from pathlib import Path

from bcfl_ids.config import ARTIFACTS_DIR
from live.edge import EdgeAgent
from live.scoring import ModelBundle
from real_device.pcaplite import read_headers_pcap

REAL_DIR = ARTIFACTS_DIR / "real_models"
# name -> (ip, numeric federation device id). The phones' DHCP leases can change; update here and in the capture
# command's -PhoneIp if so. Each device's own vote (row-count or time-windowed, and its window) is read from its
# saved model (real_device/fit_eval_normal.py's SPARSE_DEVICES), not fixed here - a fast device (phone video) and a
# slow one (a voice assistant) need very different windows; see real_device/README.md.
PHONES = {"android": ("192.168.1.7", 1), "iphone": ("192.168.1.98", 2), "alexa": ("192.168.137.136", 3)}
CAPTURES = Path(__file__).resolve().parent.parent / "real_device" / "captures"


def make_agents() -> dict:
    agents = {}
    for name, (_ip, dev) in PHONES.items():
        a = EdgeAgent(dev, ModelBundle.load(REAL_DIR / name), threshold_mode="global", own_model=True)
        a.min_rows = 10**12
        agents[name] = a
    return agents


def make_federating_agent(name: str, train_min_rows: int = 2000):
    """A real device as an ordinary federating EdgeAgent (not the own-model bypass `make_agents` builds): it starts
    from its own fitted bundle (vote included - see `make_agents`), but accumulates training rows from the real
    traffic and can take part in a federated round with live/federation.py's Coordinator, exactly as a lab device
    does. Used for the walkthrough that exercises the trust gate, signing, the ledger and IPFS on a real device
    (real_device/README.md)."""
    _ip, dev = PHONES[name]
    a = EdgeAgent(dev, ModelBundle.load(REAL_DIR / name), threshold_mode="global", seed=0)
    a.min_rows = train_min_rows
    return a


def find_capture() -> Path | None:
    """The captures/<name> folder whose chunks were written to most recently (the capture in progress, if any)."""
    best, best_t = None, -1.0
    if not CAPTURES.exists():
        return None
    for d in CAPTURES.iterdir():
        chunks = d / "chunks"
        if not chunks.is_dir():
            continue
        for f in chunks.glob("chunk_*.pcap"):
            t = f.stat().st_mtime
            if t > best_t:
                best, best_t = d, t
    return best


def load_attack_segments(path: Path) -> dict:
    """real_device.attacks.py's attack_log.jsonl -> {phone: [{"kind", "start", "end"}, ...]}. Empty if there is none yet."""
    if not path.exists():
        return {}
    ip2name = {ip: n for n, (ip, _d) in PHONES.items()}
    starts: dict = {}
    out: dict = {n: [] for n in PHONES}
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        e = json.loads(line)
        name = ip2name.get(e.get("target"))
        if name is None:
            continue
        if e["event"] == "start":
            starts[(name, e["attack"])] = e["t"]
        elif e["event"] == "stop":
            t0 = starts.pop((name, e["attack"]), None)
            if t0 is not None:
                out[name].append({"kind": e["attack"], "start": t0, "end": e["t"]})
    return out


def read_piece(path: Path, agents: dict) -> tuple[list, dict]:
    """One capture piece's packets, in order, plus the same packets grouped by phone name."""
    ip2name = {ip: n for n, (ip, _d) in PHONES.items()}
    pkts = list(read_headers_pcap(path))
    by_name: dict[str, list] = {n: [] for n in agents}
    for p in pkts:
        n = ip2name.get(p.src_ip) or ip2name.get(p.dst_ip)
        if n is not None:
            by_name[n].append(p)
    return pkts, by_name
