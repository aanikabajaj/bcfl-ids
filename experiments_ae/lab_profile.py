"""Does a second signal (endpoint novelty, live/profile.py) catch the low-rate attacks the autoencoder misses?

Two datasets, on purpose:
  lab     the simulated lab. Its attacks aim at victims the devices never talk to, which suits the novelty signal, so this is the
          FAVOURABLE case and says little about real networks.
  docker  the container capture. There the floods go to the same "cloud" container the devices use every day, on ports that
          container serves, so endpoint novelty has to work from ports alone. This is the hard case.

For each: autoencoder alert (as shipped), novelty alert, and the two combined with OR. The novelty threshold k (novel packets in 5 s)
is chosen on the lab validation split as the smallest value with at most 1 false alert per device per hour, then used unchanged.
Writes artifacts/results_lab/low_rate.json. Run: python -m experiments_ae.lab_profile [--skip-docker]
"""
from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from bcfl_ids.config import ARTIFACTS_DIR, BENIGN, CLASSES, DEVICE_IDS
from live import lab
from live.profile import EndpointProfile, endpoint_keys, windowed_count
from live.scoring import ModelBundle, Scorer, timed_vote

KS = (1, 2, 3, 5, 8, 12)
W = 5.0
COOL = 10.0


def onsets_per_hour(alert: np.ndarray, y: np.ndarray, quiet_s: float) -> float:
    on = alert & ~np.concatenate([[False], alert[:-1]]) & (y == BENIGN)
    return float(on.sum() / max(quiet_s, 1.0) * 3600.0)


def lab_device(device: int, seed: int, duration: float) -> dict:
    rec = lab.record(device, seed, duration)
    b = rec.packets
    y = lab.row_labels(rec, b.t)
    keys = endpoint_keys(b.src, b.dst, b.sport, b.dport, lab.ip_int(lab.device_ip(device)))
    lo, hi = rec.splits["train"]
    tm = (b.t >= lo) & (b.t < hi) & (y == BENIGN)
    prof = EndpointProfile().fit(keys[tm])
    bundle = ModelBundle.load(ARTIFACTS_DIR / "ae_lab")
    sc = Scorer(bundle)
    p = bundle.meta.get("params", {})
    out = {"device": device, "profile_size": int(len(prof.known)), "profile_keys": prof.known.tolist()}
    for name in ("val", "test", "stealth"):
        a, z = rec.splits[name]
        m = (b.t >= a) & (b.t < z)
        x = np.load(Path(ARTIFACTS_DIR).parent / "data" / "lab" / f"device_{device}" / f"X_{name}.npy", mmap_mode="r")
        assert len(x) == int(m.sum()), (name, len(x), int(m.sum()))
        t, ym = b.t[m], y[m]
        ae = timed_vote(t, sc.errors(np.asarray(x)) > sc.threshold, bundle.window, float(p.get("vote_seconds", 2.0)), int(p.get("min_rows", 20)))
        cnt = windowed_count(t, prof.novel(keys[m]), W)
        busy = sum(min(s.end + COOL, z) - max(s.start, a) for s in rec.segments if s.start < z and s.end + COOL > a)
        out[name] = {"y": ym.astype(np.int8), "ae": ae, "count": cnt.astype(np.int32), "quiet_s": float(max(z - a - busy, 1.0))}
    return out


def metrics(ys, ae, nov, quiet, label: str) -> dict:
    y = np.concatenate(ys)
    res = {}
    for name, alert in (("autoencoder", np.concatenate(ae)), ("novelty", np.concatenate(nov)), ("combined", np.concatenate(ae) | np.concatenate(nov))):
        ben = y == BENIGN
        att = y > 0
        per = {CLASSES[k]: float(alert[y == k].mean()) for k in range(1, len(CLASSES)) if (y == k).any()}
        res[name] = {"detection": float(alert[att].mean()) if att.any() else None, "false_positive_rate": float(alert[ben].mean()) if ben.any() else None, "per_family": per}
    return res


def run_lab(seed: int, duration: float) -> dict:
    with ProcessPoolExecutor(max_workers=3) as pool:
        parts = list(pool.map(lab_device, DEVICE_IDS, [seed] * len(DEVICE_IDS), [duration] * len(DEVICE_IDS)))
    (ARTIFACTS_DIR / "profiles_lab.json").write_text(json.dumps({str(p["device"]): p["profile_keys"] for p in parts}))   # endpoint profiles learned from normal training traffic, used by --profiles`n    # choose k on validation: novelty alone, at most 1 false alert per device per hour
    chosen = KS[-1]
    table = {}
    for k in KS:
        fa = np.mean([onsets_per_hour(p["val"]["count"] >= k, p["val"]["y"], p["val"]["quiet_s"]) for p in parts])
        table[k] = float(fa)
    for k in KS:
        if table[k] <= 1.0:
            chosen = k
            break
    out = {"chosen_k": chosen, "validation_false_alerts_per_device_hour_by_k": table, "profile_sizes": {str(p["device"]): p["profile_size"] for p in parts}}
    for name in ("test", "stealth"):
        ys = [p[name]["y"] for p in parts]
        ae = [p[name]["ae"] for p in parts]
        nov = [p[name]["count"] >= chosen for p in parts]
        r = metrics(ys, ae, nov, None, name)
        for sig, al in (("autoencoder", ae), ("novelty", nov), ("combined", [a | n for a, n in zip(ae, nov)])):
            r[sig]["false_alerts_per_device_hour"] = float(np.mean([onsets_per_hour(a, p[name]["y"], p[name]["quiet_s"]) for a, p in zip(al, parts)]))
        out[name] = r
    return out


# ------------------------------------------------------------------------------ container capture
def run_docker(k_values) -> dict:
    from bcfl_ae.data import load_ae_clients
    from bcfl_ae.detect import DetectParams
    from bcfl_ae.federated import ae_config, run_ae_simulation
    from experiments_ae.lab_ae import model_from
    from live.docker_lab import CAPTURE, COOLDOWN, DEVICES, ROWS, SPLITS, WARMUP, load_truth
    from live.pcaptail import read_pcap_fast
    from live.scoring import timed_vote as tv
    from bcfl_ids.scaler import Scale  # noqa: F401

    started, segs = load_truth()
    pkts = list(read_pcap_fast(CAPTURE / "lab.pcap"))
    ids = list(DEVICES)
    r = run_ae_simulation(load_ae_clients(1.0, base=ROWS, devices=ids), ae_config(defence="fedavg", rounds=20, seed=1, lr=1e-3, local_epochs=3), DetectParams(q=0.99, window=80), eval_split=None)
    model, scale, thr = model_from(r["weights"]), r["scale"], r["threshold"]
    from bcfl_ae.model import row_errors
    addr: dict[str, int] = {}

    def ip(s: str) -> int:
        return addr.setdefault(s, len(addr) + 1)
    per_dev = {}
    for k, (name, my_ip, profile) in DEVICES.items():
        ps = sorted((p for p in pkts if p.src_ip == my_ip or p.dst_ip == my_ip), key=lambda p: p.t)
        t0 = started[name]
        t = np.fromiter((p.t - t0 for p in ps), dtype=np.float64, count=len(ps))
        y = np.zeros(len(ps), dtype=np.int16)
        y[t < WARMUP] = -1
        for s in (s for s in segs if s["device"] == name):
            a, b = s["start"] - t0, s["end"] - t0
            y[(t >= a) & (t < b)] = CLASSES.index(s["kind"])
            y[(t >= b) & (t < b + COOLDOWN)] = -1
        src = np.array([ip(p.src_ip) for p in ps]); dst = np.array([ip(p.dst_ip) for p in ps])
        sp = np.array([p.sport for p in ps]); dp = np.array([p.dport for p in ps])
        keys = endpoint_keys(src, dst, sp, dp, ip(my_ip))
        lo, hi = SPLITS["train"]
        prof = EndpointProfile().fit(keys[(t >= lo) & (t < hi) & (y == BENIGN)])
        lo, hi = SPLITS["test"]
        m = (t >= lo) & (t < hi)
        x = np.load(ROWS / f"device_{k}" / "X_test.npy")
        assert len(x) == int(m.sum()), (k, len(x), int(m.sum()))
        ae = tv(t[m], row_errors(model, scale.apply(x)) > thr, 80, 2.0, 20)
        per_dev[k] = {"y": y[m].astype(np.int8), "ae": ae, "count": windowed_count(t[m], prof.novel(keys[m]), W), "profile": int(len(prof.known)), "novel_share_benign": float(prof.novel(keys[m])[y[m] == BENIGN].mean())}
    out = {"profile_sizes": {str(k): v["profile"] for k, v in per_dev.items()}, "novel_packet_share_in_normal_test_traffic": {str(k): v["novel_share_benign"] for k, v in per_dev.items()}, "by_k": {}}
    for kv in k_values:
        ys = [v["y"] for v in per_dev.values()]
        ae = [v["ae"] for v in per_dev.values()]
        nov = [v["count"] >= kv for v in per_dev.values()]
        out["by_k"][str(kv)] = metrics(ys, ae, nov, None, "docker")
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--duration", type=float, default=12000.0)
    ap.add_argument("--skip-docker", action="store_true")
    ap.add_argument("--skip-lab", action="store_true")
    a = ap.parse_args()
    out_path = ARTIFACTS_DIR / "results_lab" / "low_rate.json"
    res = json.loads(out_path.read_text()) if out_path.exists() else {}
    if not a.skip_lab:
        res["simulated_lab"] = run_lab(a.seed, a.duration)
        print(json.dumps(res["simulated_lab"], indent=1)[:6000], flush=True)
        out_path.write_text(json.dumps(res, indent=1))
    if not a.skip_docker:
        res["container_lab"] = run_docker((1, 3, 5, 10))
        print(json.dumps(res["container_lab"], indent=1)[:6000], flush=True)
        out_path.write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
