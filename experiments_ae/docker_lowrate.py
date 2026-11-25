"""Low-rate attacks inside endpoints the devices already use, on real container traffic.

Capture first:   BCFL_DOCKER_SCHEDULE=lowrate python -m live.docker_lab run --minutes 16
Then:            python -m experiments_ae.docker_lowrate

Attacks run at 5 to 20% of their nominal packet rate against the lab's own cloud container, on ports it serves. For every attack
window we report the share of its packets under an alert and whether any alert fired inside it (event level), for the autoencoder
(trained on this capture's own normal traffic), the endpoint-novelty signal, and both combined.
Writes artifacts/results_lab/docker_lowrate.json.
"""
from __future__ import annotations

import json

import numpy as np

from bcfl_ids.config import ARTIFACTS_DIR, BENIGN, CLASSES
from live.profile import EndpointProfile, endpoint_keys, windowed_count

K = 3
W = 5.0


def main() -> None:
    from bcfl_ae.data import load_ae_clients
    from bcfl_ae.detect import DetectParams
    from bcfl_ae.federated import ae_config, run_ae_simulation
    from bcfl_ae.model import row_errors
    from experiments_ae.lab_ae import model_from
    from live.docker_lab import CAPTURE, COOLDOWN, DEVICES, ROWS, SPLITS, WARMUP, build_rows, load_truth
    from live.pcaptail import read_pcap_fast
    from live.scoring import timed_vote

    info = build_rows()                                   # capture -> per-device feature arrays under data/dockerlab
    started, segs = load_truth()
    pkts = list(read_pcap_fast(CAPTURE / "lab.pcap"))
    ids = list(DEVICES)
    r = run_ae_simulation(load_ae_clients(1.0, base=ROWS, devices=ids), ae_config(defence="fedavg", rounds=20, seed=1, lr=1e-3, local_epochs=3), DetectParams(q=0.99, window=80), eval_split=None)
    model, scale, thr = model_from(r["weights"]), r["scale"], r["threshold"]
    addr: dict[str, int] = {}

    def ip(s: str) -> int:
        return addr.setdefault(s, len(addr) + 1)
    rows = []
    benign = {"autoencoder": [], "novelty": [], "combined": []}
    for k, (name, my_ip, profile) in DEVICES.items():
        ps = sorted((p for p in pkts if p.src_ip == my_ip or p.dst_ip == my_ip), key=lambda p: p.t)
        t0 = started[name]
        t = np.fromiter((p.t - t0 for p in ps), dtype=np.float64, count=len(ps))
        y = np.zeros(len(ps), dtype=np.int16)
        y[t < WARMUP] = -1
        mine = [s for s in segs if s["device"] == name]
        for s in mine:
            a, b = s["start"] - t0, s["end"] - t0
            y[(t >= a) & (t < b)] = CLASSES.index(s["kind"])
            y[(t >= b) & (t < b + COOLDOWN)] = -1
        keys = endpoint_keys(np.array([ip(p.src_ip) for p in ps]), np.array([ip(p.dst_ip) for p in ps]), np.array([p.sport for p in ps]), np.array([p.dport for p in ps]), ip(my_ip))
        lo, hi = SPLITS["train"]
        prof = EndpointProfile().fit(keys[(t >= lo) & (t < hi) & (y == BENIGN)])
        lo, hi = SPLITS["test"]
        m = (t >= lo) & (t < hi)
        x = np.load(ROWS / f"device_{k}" / "X_test.npy")
        assert len(x) == int(m.sum())
        tt, yy = t[m], y[m]
        ae = timed_vote(tt, row_errors(model, scale.apply(x)) > thr, 80, 2.0, 20)
        nov = windowed_count(tt, prof.novel(keys[m]), W) >= K
        al = {"autoencoder": ae, "novelty": nov, "combined": ae | nov}
        for sig in benign:
            benign[sig].append(al[sig][yy == BENIGN])
        for s in mine:
            a, b = s["start"] - t0, s["end"] - t0
            w = (tt >= a) & (tt < b)
            if not w.any():
                continue
            rows.append({"device": name, "kind": s["kind"], "intensity": s.get("intensity", 1.0), "packets": int(w.sum()), "packets_per_s": round(float(w.sum() / max(b - a, 1e-9)), 1),
                         **{f"{sig}_share": float(al[sig][w].mean()) for sig in al}, **{f"{sig}_event": bool(al[sig][w].any()) for sig in al}})
    out = {"novelty_k": K, "false_positive_rate_normal_rows": {sig: float(np.concatenate(v).mean()) for sig, v in benign.items()}, "attack_windows": rows, "by_intensity": {}}
    for inten in sorted({r_["intensity"] for r_ in rows}):
        sel = [r_ for r_ in rows if r_["intensity"] == inten]
        out["by_intensity"][str(inten)] = {"windows": len(sel), **{f"{sig}_share": float(np.mean([r_[f"{sig}_share"] for r_ in sel])) for sig in ("autoencoder", "novelty", "combined")},
                                           **{f"{sig}_events_detected": int(sum(r_[f"{sig}_event"] for r_ in sel)) for sig in ("autoencoder", "novelty", "combined")}}
    out["by_kind"] = {kd: {"windows": len(sel), **{f"{sig}_share": float(np.mean([r_[f"{sig}_share"] for r_ in sel])) for sig in ("autoencoder", "novelty", "combined")}}
                      for kd in sorted({r_["kind"] for r_ in rows}) for sel in [[r_ for r_ in rows if r_["kind"] == kd]]}
    (ARTIFACTS_DIR / "results_lab" / "docker_lowrate.json").write_text(json.dumps(out, indent=1))
    print(json.dumps({k_: out[k_] for k_ in ("false_positive_rate_normal_rows", "by_intensity", "by_kind")}, indent=1))


if __name__ == "__main__":
    main()
