"""Per-packet latency under real-time load: how long after a packet arrives is its verdict ready?

    python -m live.latency --seconds 120 --devices 1 2 3 4 5 6 7 8 9 --out artifacts/results_lab/latency.json

Packets arrive at their recorded times (real time, 1x). The loop wakes every `--poll` ms, takes every packet that has
arrived, runs the full edge pipeline (features, autoencoder, vote) and records, for each packet, the wall time from its
arrival to the end of that batch. A single Python thread serves every device, which is the worst case for one process.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from bcfl_ids.config import ARTIFACTS_DIR, DEVICE_IDS

from .edge import EdgeAgent
from .scoring import ModelBundle
from .sources import RecordedSource


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model", default=str(ARTIFACTS_DIR / "ae_lab"))
    p.add_argument("--start", type=float, default=9620.0)
    p.add_argument("--seconds", type=float, default=120.0)
    p.add_argument("--devices", type=int, nargs="*", default=list(DEVICE_IDS))
    p.add_argument("--poll", type=float, default=10.0, help="milliseconds between batches")
    p.add_argument("--out", default="")
    a = p.parse_args()

    bundle = ModelBundle.load(Path(a.model))
    agents = {d: EdgeAgent(d, bundle) for d in a.devices}
    src = {d: RecordedSource(d, 0, 12000.0, a.start - 60.0, a.start + a.seconds) for d in a.devices}   # 60 s of lead-in to warm the windows
    for d in a.devices:                                   # warm up without timing
        pk, _ = src[d].pop(a.start)
        agents[d].process(pk)
    lat, batch_pkts, batch_ms, alerts_wall = [], [], [], []
    wall0 = time.perf_counter()
    stream0 = a.start
    onset: dict[int, float] = {}
    while True:
        elapsed = time.perf_counter() - wall0
        if elapsed >= a.seconds:
            break
        now_stream = stream0 + elapsed
        t_batch = time.perf_counter()
        total = 0
        for d, ag in agents.items():
            pk, y = src[d].pop(now_stream)
            if not pk:
                continue
            res = ag.process(pk)
            done = time.perf_counter()
            arrive = wall0 + (np.asarray(res["t"]) - stream0)
            lat.append((done - arrive) * 1000.0)
            total += len(pk)
        if total:
            batch_pkts.append(total)
            batch_ms.append((time.perf_counter() - t_batch) * 1000.0)
        spare = a.poll / 1000.0 - (time.perf_counter() - t_batch)
        if spare > 0:
            time.sleep(spare)
    L = np.concatenate(lat) if lat else np.zeros(1)
    B = np.asarray(batch_ms) if batch_ms else np.zeros(1)
    out = {"devices": a.devices, "stream_seconds": a.seconds, "packets": int(sum(batch_pkts)), "packets_per_second": round(sum(batch_pkts) / a.seconds, 1),
           "per_packet_latency_ms": {k: float(np.percentile(L, q)) for k, q in (("p50", 50), ("p95", 95), ("p99", 99), ("p999", 99.9))} | {"max": float(L.max()), "mean": float(L.mean())},
           "batch_ms": {"p50": float(np.percentile(B, 50)), "p99": float(np.percentile(B, 99)), "max": float(B.max())},
           "largest_batch_packets": int(max(batch_pkts) if batch_pkts else 0),
           "alerts": sum(ag.counters["alerts"] for ag in agents.values()),
           "note": "latency = wall time from a packet's arrival to the end of the batch that scored it, one Python thread for all devices; capture and network time not included"}
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
