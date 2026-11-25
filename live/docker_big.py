"""A larger container lab: eight device types, 48 minutes per capture, several independent captures.

    python -m live.docker_big run --seeds 1 2 3          # one capture per seed, one after the other (about 50 minutes each)
    python -m live.docker_big rows --seeds 1 2 3         # captures -> per-device feature arrays under data/dockerbig/s<seed>

Same idea as live/docker_lab.py (internal Docker network, no route out, floods aimed at the lab's own "cloud" container) with more
of everything: eight device types, a longer normal window so sparse devices get hundreds of rows, and attack windows in the test
split only (six at full rate, then six at 5 to 20% of the rate against ports the devices already use). The seed fixes the attack
schedule; the traffic itself is not seeded, so each capture is an independent run.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import time

import numpy as np

from bcfl_ids.config import CLASSES, ROOT
from bcfl_ids.data import signed_log

from .extractor import NAMES, FeatureExtractor
from .pcaptail import read_pcap_fast

DOCKER_DIR = ROOT / "docker"
CAPTURES = DOCKER_DIR / "capture_big"
ROWS = ROOT / "data" / "dockerbig"
COMPOSE = DOCKER_DIR / "docker-compose.big.yml"
PROFILES = ("thermostat", "camera", "doorbell", "smart_plug", "sensor", "speaker", "hub", "lightbulb")
DEVICES = {k + 1: (f"dev{k + 1}", f"172.28.0.{11 + k}", p) for k, p in enumerate(PROFILES)}
COOLDOWN, WARMUP = 10.0, 60.0
SPLITS = {"train": (60.0, 1500.0), "val": (1510.0, 1810.0), "test": (1820.0, 1e9)}   # seconds since the device container started
RUN_SECONDS = 3250.0
# The feature extractor keeps statistics over windows up to about 100 s (time constant), so normal traffic stays distorted for 5 minutes or more
# after an attack. The first version of this lab started attacks 30 s into the test window and left no clean normal traffic (see
# docs/DOCKER_BIG.md); the test window now opens with 10 minutes without any attack and the attacks follow.
FIRST_ATTACK, LOWRATE_START = 2450, 2800
KINDS = ("mirai_syn", "mirai_ack", "mirai_udp", "mirai_udpplain", "gafgyt_junk")
LOW = (0.05, 0.1, 0.2)


def schedule(device: int, seed: int) -> str:
    """Six full-rate attacks from t=1850, then six low-rate ones from t=2250; devices are staggered so floods rarely overlap."""
    rng = np.random.default_rng(seed * 100 + device)
    off = (device - 1) * 6.0
    items = []
    kinds = list(rng.permutation(KINDS)) + [KINDS[int(rng.integers(len(KINDS)))]]
    for i, kd in enumerate(kinds[:6]):
        items.append(f"{kd}@{FIRST_ATTACK + off + i * 50:.0f}:15")
    kinds = list(rng.permutation(KINDS)) + [KINDS[int(rng.integers(len(KINDS)))]]
    for i, kd in enumerate(kinds[:6]):
        items.append(f"{kd}@{LOWRATE_START + off + i * 55:.0f}:20:{LOW[(i + device) % 3]}")
    return ",".join(items)


def compose_text(seed: int) -> str:
    cap = f"./capture_big/s{seed}"
    out = [f"name: bcfl-big", "", "x-device: &device", "  build: .", "  image: bcfl-lab:latest", "  cap_add: [NET_RAW]", f'  volumes: ["{cap}:/capture"]',
           "  depends_on: [cloud]", "  networks: [lab]", "", "services:", "  cloud:", "    build: .", "    image: bcfl-lab:latest", '    command: ["--role", "cloud"]',
           "    networks:", "      lab: { ipv4_address: 172.28.0.2 }", "", "  sniffer:", "    image: bcfl-lab:latest", '    command: ["--role", "sniff", "--out", "/capture/lab.pcap"]',
           '    network_mode: "service:cloud"', "    cap_add: [NET_RAW, NET_ADMIN]", f'    volumes: ["{cap}:/capture"]', "    depends_on: [cloud]", ""]
    for k, (name, ip, prof) in DEVICES.items():
        out += [f"  {name}:", "    <<: *device", f'    command: ["--role", "device", "--name", "{name}", "--profile", "{prof}", "--attacks", "{schedule(k, seed)}"]',
                "    networks:", f"      lab: {{ ipv4_address: {ip} }}", ""]
    out += ["networks:", "  lab:", "    driver: bridge", "    internal: true", "    ipam:", "      config: [{ subnet: 172.28.0.0/24 }]", ""]
    return "\n".join(out)


def _env() -> dict:
    env = dict(os.environ)
    env["Path"] = env.get("Path", "") + r";C:\Program Files\Docker\Docker\resources\bin"
    return env


def compose(*args: str, check: bool = True) -> subprocess.CompletedProcess:
    return subprocess.run(["docker", "compose", "-f", str(COMPOSE), *args], cwd=DOCKER_DIR, env=_env(), check=check, capture_output=True, text=True)


def run_one(seed: int, seconds: float = RUN_SECONDS) -> None:
    cap = CAPTURES / f"s{seed}"
    if cap.exists():
        shutil.rmtree(cap, ignore_errors=True)
    cap.mkdir(parents=True, exist_ok=True)
    COMPOSE.write_text(compose_text(seed))
    compose("down", "--remove-orphans", check=False)
    print(compose("up", "-d", "--build").stderr[-300:], flush=True)
    t0 = time.time()
    try:
        while time.time() - t0 < seconds:
            time.sleep(60)
            size = (cap / "lab.pcap").stat().st_size if (cap / "lab.pcap").exists() else 0
            print(f"seed {seed}: {int(time.time() - t0)} s, capture {size / 1e6:.1f} MB", flush=True)
    finally:
        (cap / "containers.log").write_text(compose("logs", "--no-color", "--tail", "5", check=False).stdout)
        compose("down", "--remove-orphans", check=False)
    print("stopped; capture in", cap, flush=True)


def load_truth(cap) -> tuple[dict, list[dict]]:
    started, segs = {}, []
    for line in (cap / "truth.jsonl").read_text().splitlines():
        r = json.loads(line)
        if r["kind"] == "started":
            started[r["device"]] = r["start"]
        else:
            segs.append(r)
    return started, segs


def build_rows(seed: int) -> dict:
    cap, base = CAPTURES / f"s{seed}", ROWS / f"s{seed}"
    started, segs = load_truth(cap)
    pkts = list(read_pcap_fast(cap / "lab.pcap"))
    by_ip = {ip: [] for _, ip, _ in DEVICES.values()}
    for p in pkts:
        if p.src_ip in by_ip:
            by_ip[p.src_ip].append(p)
        elif p.dst_ip in by_ip:
            by_ip[p.dst_ip].append(p)
    if base.exists():
        shutil.rmtree(base)
    info = {"seed": seed, "packets_in_capture": len(pkts), "devices": {}}
    for k, (name, ip, profile) in DEVICES.items():
        ps = sorted(by_ip[ip], key=lambda p: p.t)
        t0 = started[name]
        feats = signed_log(FeatureExtractor().process(ps)).astype(np.float32)
        t = np.fromiter((p.t - t0 for p in ps), dtype=np.float64, count=len(ps))
        y = np.zeros(len(ps), dtype=np.int16)
        y[t < WARMUP] = -1
        mine = [s for s in segs if s["device"] == name]
        for s in mine:
            a, b = s["start"] - t0, s["end"] - t0
            y[(t >= a) & (t < b)] = CLASSES.index(s["kind"])
            y[(t >= b) & (t < b + COOLDOWN)] = -1
        d = base / f"device_{k}"
        d.mkdir(parents=True, exist_ok=True)
        counts = {}
        for split, (lo, hi) in SPLITS.items():
            m = (t >= lo) & (t < hi)
            np.save(d / f"X_{split}.npy", feats[m]); np.save(d / f"y_{split}.npy", y[m].astype(np.int8)); np.save(d / f"t_{split}.npy", t[m])
            counts[split] = {CLASSES[c]: int((y[m] == c).sum()) for c in range(len(CLASSES)) if (y[m] == c).any()}
        (d / "segments.json").write_text(json.dumps({"splits": {k_: list(v) for k_, v in SPLITS.items()}, "segments": [
            {"kind": s["kind"], "start": s["start"] - t0, "end": s["end"] - t0, "intensity": s.get("intensity", 1.0), "variant": "normal"} for s in mine]}))
        info["devices"][str(k)] = {"name": name, "profile": profile, "packets": len(ps), "counts": counts}
    (base / "features.json").write_text(json.dumps(NAMES))
    (base / "info.json").write_text(json.dumps(info, indent=1))
    return info


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("command", choices=("run", "rows"))
    p.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
    p.add_argument("--seconds", type=float, default=RUN_SECONDS)
    a = p.parse_args()
    for s in a.seeds:
        if a.command == "run":
            run_one(s, a.seconds)
        else:
            info = build_rows(s)
            print(s, {k: v["counts"]["test"].get("benign", 0) for k, v in info["devices"].items()}, flush=True)


if __name__ == "__main__":
    main()
