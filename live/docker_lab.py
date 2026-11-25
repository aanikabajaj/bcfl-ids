"""The container lab: run it, then turn the capture into the same per-device arrays as the simulated lab and evaluate.

    python -m live.docker_lab run --minutes 15.5        # build the image, start three devices + cloud + sniffer, wait, stop
    python -m live.docker_lab analyse                   # capture -> features -> models -> artifacts/results_lab/docker_lab.json

The containers sit on an internal Docker network with no route to the internet; the floods are aimed at the lab's own cloud
container. Real kernels, real sockets and real packets, but a small lab: three devices.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import time
from pathlib import Path

import numpy as np

from bcfl_ids.config import ARTIFACTS_DIR, CLASSES, ROOT
from bcfl_ids.data import signed_log

from .extractor import NAMES, FeatureExtractor
from .pcaptail import read_pcap_fast

DOCKER_DIR = ROOT / "docker"
CAPTURE = DOCKER_DIR / "capture"
ROWS = ROOT / "data" / "dockerlab"
OUT = ARTIFACTS_DIR / "results_lab"
DEVICES = {1: ("dev1", "172.28.0.11", "thermostat"), 2: ("dev2", "172.28.0.12", "camera"), 3: ("dev3", "172.28.0.13", "doorbell")}
COOLDOWN, WARMUP = 10.0, 60.0
# time windows in seconds since the device container started (same idea as the simulated lab: purge gaps between splits)
SPLITS = {"train": (60.0, 540.0), "val": (550.0, 620.0), "test": (630.0, 1e9)}

ATTACKS = {
    "DEV1_ATTACKS": "mirai_syn@150:10,mirai_ack@560:8,mirai_syn@650:15,mirai_udp@700:15,mirai_ack@750:15,mirai_udpplain@800:15,gafgyt_junk@850:15",
    "DEV2_ATTACKS": "mirai_udp@165:10,mirai_syn@575:8,mirai_ack@665:15,gafgyt_junk@715:15,mirai_udpplain@765:15,mirai_syn@815:15,mirai_udp@865:15",
    "DEV3_ATTACKS": "gafgyt_junk@180:10,mirai_udpplain@590:8,mirai_udpplain@680:15,mirai_syn@730:15,mirai_udp@780:15,gafgyt_junk@830:15,mirai_ack@880:15",
}


# Second schedule: attacks at 5 to 20% of the nominal packet rate against the same server and ports the devices use every day.
# Third field = intensity. Used by experiments_ae/docker_lowrate.py (set BCFL_DOCKER_SCHEDULE=lowrate).
LOWRATE_ATTACKS = {
    "DEV1_ATTACKS": "mirai_udpplain@650:20:0.2,mirai_udpplain@700:20:0.05,mirai_syn@750:20:0.05,gafgyt_junk@800:20:0.05,mirai_udp@850:20:0.05,mirai_ack@900:15:0.05",
    "DEV2_ATTACKS": "gafgyt_junk@650:20:0.2,mirai_syn@700:20:0.2,mirai_udpplain@750:20:0.1,mirai_ack@800:20:0.05,mirai_udp@850:20:0.2,gafgyt_junk@900:15:0.05",
    "DEV3_ATTACKS": "mirai_syn@650:20:0.05,mirai_udpplain@700:20:0.05,mirai_udp@750:20:0.05,gafgyt_junk@800:20:0.2,mirai_ack@850:20:0.2,mirai_udpplain@900:15:0.2",
}


def docker_env() -> dict:
    env = {**os.environ, **(LOWRATE_ATTACKS if os.environ.get("BCFL_DOCKER_SCHEDULE") == "lowrate" else ATTACKS)}
    env["Path"] = os.environ.get("Path", "") + r";C:\Program Files\Docker\Docker\resources\bin"
    return env


def compose(*args: str, check: bool = True) -> subprocess.CompletedProcess:
    return subprocess.run(["docker", "compose", *args], cwd=DOCKER_DIR, env=docker_env(), check=check, capture_output=True, text=True)


def run(minutes: float) -> None:
    if CAPTURE.exists():
        shutil.rmtree(CAPTURE, ignore_errors=True)
    CAPTURE.mkdir(parents=True, exist_ok=True)
    compose("down", "--remove-orphans", check=False)
    print(compose("up", "-d", "--build").stderr[-400:])
    t0 = time.time()
    try:
        while time.time() - t0 < minutes * 60:
            time.sleep(30)
            size = (CAPTURE / "lab.pcap").stat().st_size if (CAPTURE / "lab.pcap").exists() else 0
            print(f"{int(time.time() - t0)} s, capture {size / 1e6:.1f} MB", flush=True)
    finally:
        logs = compose("logs", "--no-color", "--tail", "5", check=False).stdout
        (CAPTURE / "containers.log").write_text(logs)
        compose("down", "--remove-orphans", check=False)
    print("stopped; capture in", CAPTURE)


# ---------------------------------------------------------------------------- analysis
def load_truth() -> tuple[dict, list[dict]]:
    started, segs = {}, []
    for line in (CAPTURE / "truth.jsonl").read_text().splitlines():
        r = json.loads(line)
        if r["kind"] == "started":
            started[r["device"]] = r["start"]
        else:
            segs.append(r)
    return started, segs


def build_rows() -> dict:
    started, segs = load_truth()
    pkts = list(read_pcap_fast(CAPTURE / "lab.pcap"))
    by_ip = {ip: [] for _, ip, _ in DEVICES.values()}
    for p in pkts:
        if p.src_ip in by_ip:
            by_ip[p.src_ip].append(p)
        elif p.dst_ip in by_ip:
            by_ip[p.dst_ip].append(p)
    info = {"packets_in_capture": len(pkts), "devices": {}}
    if ROWS.exists():
        shutil.rmtree(ROWS)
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
        d = ROWS / f"device_{k}"
        d.mkdir(parents=True, exist_ok=True)
        counts = {}
        for split, (lo, hi) in SPLITS.items():
            m = (t >= lo) & (t < hi)
            np.save(d / f"X_{split}.npy", feats[m]); np.save(d / f"y_{split}.npy", y[m].astype(np.int8)); np.save(d / f"t_{split}.npy", t[m])
            counts[split] = {CLASSES[c]: int((y[m] == c).sum()) for c in range(len(CLASSES)) if (y[m] == c).any()}
        (d / "segments.json").write_text(json.dumps({"splits": {k_: list(v) for k_, v in SPLITS.items()}, "segments": [
            {"kind": s["kind"], "start": s["start"] - t0, "end": s["end"] - t0, "intensity": 1.0, "variant": "normal"} for s in mine]}))
        info["devices"][str(k)] = {"name": name, "profile": profile, "packets": len(ps), "counts": counts}
    (ROWS / "features.json").write_text(json.dumps(NAMES))
    return info


def analyse() -> dict:
    import torch

    from bcfl_ae.data import load_ae_clients
    from bcfl_ae.detect import DetectParams
    from bcfl_ae.federated import ae_config, run_ae_simulation
    from bcfl_ae.model import row_errors
    from bcfl_ids.scaler import Scale
    from experiments_ae.lab_ae import device_thresholds, model_from
    from experiments_ae.lab_eval import evaluate_lab, load_split

    from .scoring import ModelBundle

    OUT.mkdir(parents=True, exist_ok=True)
    result = build_rows()
    ids = list(DEVICES)
    VOTE = {"vote_seconds": 2.0, "min_rows": 20}

    # 1) the model trained on the simulated lab, applied to real container traffic
    b = ModelBundle.load(ARTIFACTS_DIR / "ae_lab")
    sim_model, sim_scale = model_from(torch.from_numpy(np.asarray(b.weights, dtype=np.float32))), Scale(b.mean, b.std)
    ev = evaluate_lab(sim_model, sim_scale, b.threshold, 80, "test", base=ROWS, devices=ids, **VOTE)
    benign_val = np.concatenate([np.asarray(load_split(k, "train", ROWS)[0])[load_split(k, "train", ROWS)[1] == 0] for k in ids])
    result["simulated_lab_model_on_container_traffic"] = {"auc": ev["auc"], "detection": ev["smoothed"]["detection_rate"], "false_positive_rate": ev["smoothed"]["false_positive_rate"],
                                                         "benign_rows_flagged_raw": float((row_errors(sim_model, sim_scale.apply(benign_val)) > b.threshold).mean())}

    # 2) a model trained on the container lab's own normal traffic (three clients, so plain averaging)
    clients = load_ae_clients(1.0, base=ROWS, devices=ids)
    best = None
    for epochs in (1, 3, 10):
        r = run_ae_simulation(clients, ae_config(defence="fedavg", rounds=20, seed=1, lr=1e-3, local_epochs=epochs), DetectParams(q=0.99, window=80), eval_split=None)
        model, scale = model_from(r["weights"]), r["scale"]
        val = evaluate_lab(model, scale, r["threshold"], 80, "val", base=ROWS, devices=ids, **VOTE)
        score = (val["smoothed"]["detection_rate"] or 0) - 5 * (val["smoothed"]["false_positive_rate"] or 0)
        print("epochs", epochs, "val detection", val["smoothed"]["detection_rate"], "fpr", val["smoothed"]["false_positive_rate"], flush=True)
        if best is None or score > best[0]:
            best = (score, epochs, r)
    _, epochs, r = best
    model, scale = model_from(r["weights"]), r["scale"]
    test = evaluate_lab(model, scale, r["threshold"], 80, "test", base=ROWS, devices=ids, **VOTE)
    s = test["smoothed"]
    result["container_trained_model"] = {"epochs_chosen_on_validation": epochs, "threshold": r["threshold"], "auc": test["auc"], "detection": s["detection_rate"], "false_positive_rate": s["false_positive_rate"],
                                         "mcc": s["mcc"], "per_family_detection": s["per_family_detection"], "per_device": test["per_device"], "delay_summary": test["delay_summary"],
                                         "false_alerts_per_hour_per_device": test["false_alerts_per_hour_per_device"]}
    # 3) how different is container traffic from the simulated lab?
    lab_rows = np.concatenate([np.asarray(load_split(k, "train")[0])[load_split(k, "train")[1] == 0][::20] for k in range(1, 10)])
    docker_med = np.median(benign_val, axis=0)
    lo, hi = np.percentile(lab_rows, 5, axis=0), np.percentile(lab_rows, 95, axis=0)
    result["feature_shift_vs_simulated_lab"] = {"features_with_median_outside_simulated_p5_p95": int(((docker_med < lo) | (docker_med > hi)).sum()), "of": len(NAMES)}
    (OUT / "docker_lab.json").write_text(json.dumps(result, indent=1, default=float))
    return result


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("command", choices=("run", "analyse"))
    p.add_argument("--minutes", type=float, default=15.5)
    a = p.parse_args()
    if a.command == "run":
        run(a.minutes)
    else:
        print(json.dumps(analyse(), indent=1, default=float))


if __name__ == "__main__":
    main()
