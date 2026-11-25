"""Generate the virtual lab recordings and turn them into the same per-device array layout as data/processed.

    python -m experiments_ae.build_lab            # writes data/lab/

For each of the nine lab devices: generate its packet stream (benign behaviour plus scripted attacks), run the packets
through the live feature extractor in time order, apply the same signed-log transform as the dataset pipeline, label
each row from the ground-truth schedule, and split by time into train / val / test / stealth. Purge gaps and the
attack cool-down are dropped, so a test row's feature windows never overlap training rows.
"""
from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict

import numpy as np

from bcfl_ids.config import CLASSES, DEVICE_IDS, ROOT
from bcfl_ids.data import signed_log
from live import lab
from live.extractor import NAMES, FeatureExtractor

LAB_DIR = ROOT / "data" / "lab"


def build_device(device: int, seed: int, duration: float, out_dir: str) -> dict:
    t0 = time.time()
    rec = lab.record(device, seed, duration)
    b = rec.packets
    ex = FeatureExtractor()
    feats = np.empty((len(b), len(NAMES)), dtype=np.float32)
    step = 50_000
    for lo in range(0, len(b), step):
        hi = min(len(b), lo + step)
        feats[lo:hi] = signed_log(ex.process(b.to_pkts(lo, hi))).astype(np.float32)
    y = lab.row_labels(rec, b.t)
    d = __import__("pathlib").Path(out_dir) / f"device_{device}"
    d.mkdir(parents=True, exist_ok=True)
    counts = {}
    for name, (a, z) in rec.splits.items():
        # y == -1 rows (the cool-down after an attack) stay in, so a streaming detector sees the stream unbroken; the
        # evaluation simply does not count them. Warm-up rows lie outside every split range.
        m = (b.t >= a) & (b.t < z)
        np.save(d / f"X_{name}.npy", feats[m])
        np.save(d / f"y_{name}.npy", y[m].astype(np.int8))
        np.save(d / f"t_{name}.npy", b.t[m])
        counts[name] = {CLASSES[k]: int((y[m] == k).sum()) for k in range(len(CLASSES)) if (y[m] == k).any()}
    (d / "segments.json").write_text(json.dumps({"splits": rec.splits, "segments": [asdict(s) for s in rec.segments]}, indent=1))
    return {"device": device, "name": lab.PROFILES[device], "packets": len(b), "counts": counts, "seconds": round(time.time() - t0, 1)}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--duration", type=float, default=12000.0)
    p.add_argument("--out", default=str(LAB_DIR))
    args = p.parse_args()
    from pathlib import Path
    Path(args.out).mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(max_workers=9) as pool:
        futures = [pool.submit(build_device, d, args.seed, args.duration, args.out) for d in DEVICE_IDS]
        results = [f.result() for f in futures]
    for r in results:
        print(r["device"], r["name"], r["packets"], "packets,", r["seconds"], "s", flush=True)
    Path(args.out, "counts.json").write_text(json.dumps({"seed": args.seed, "duration": args.duration, "devices": results}, indent=1))
    Path(args.out, "features.json").write_text(json.dumps(NAMES))
    print("wrote", args.out)


if __name__ == "__main__":
    main()
