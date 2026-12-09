"""Turn a headers-only capture into per-device feature rows (115 features, signed-log), keeping every `--keep`-th row.

Each phone gets its own extractor that sees only that phone's packets, as in the container lab. Every packet updates the
running statistics, but only every `--keep`-th row is stored, so an hour of video fits in memory.
Run: python -m real_device.make_features --pcap real_device/captures/normal1/headers.pcap --out real_device/captures/normal1/features.npz --device android=192.168.1.14 --device iphone=192.168.1.33
"""
from __future__ import annotations

import argparse
import time

import numpy as np

from bcfl_ids.data import signed_log
from live.extractor import FeatureExtractor

from .pcaplite import read_headers_pcap


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pcap", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", action="append", required=True, help="name=ip (repeat)")
    ap.add_argument("--keep", type=int, default=10)
    a = ap.parse_args()
    devs = dict(d.split("=") for d in a.device)
    ip2name = {ip: n for n, ip in devs.items()}
    ext = {n: FeatureExtractor() for n in devs}
    rows = {n: [] for n in devs}; times = {n: [] for n in devs}; seen = {n: 0 for n in devs}
    t0 = time.time(); total = 0
    for p in read_headers_pcap(a.pcap):
        name = ip2name.get(p.src_ip) or ip2name.get(p.dst_ip)
        if name is None:
            continue
        v = ext[name].update(p)
        seen[name] += 1; total += 1
        if seen[name] % a.keep == 0:
            rows[name].append(v.astype(np.float32)); times[name].append(p.t)
        if total % 1_000_000 == 0:
            print(f"{total:,} packets, {time.time() - t0:.0f}s", flush=True)
    out = {}
    for n in devs:
        x = signed_log(np.stack(rows[n]).astype(np.float64)).astype(np.float32)
        out[f"{n}_x"] = x; out[f"{n}_t"] = np.asarray(times[n]); out[f"{n}_seen"] = np.int64(seen[n])
        print(n, "packets", seen[n], "rows kept", len(x))
    np.savez(a.out, **out)
    print(f"done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
