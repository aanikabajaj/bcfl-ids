"""The larger container lab: how much own normal traffic does a device need, how well are full-rate and low-rate attacks found, how many false alerts.

Capture first:  python -m live.docker_big run --seeds 1 2 3 ; python -m live.docker_big rows --seeds 1 2 3
Then:           python -m experiments_ae.docker_big [--fracs 0.05 0.1 0.25 0.5 1.0] [--seeds 1 2 3]
Report only:    python -m experiments_ae.docker_big --report

For each capture (seed) and each of the eight devices, a local autoencoder is trained on that device's own normal traffic from the train window
(a growing share of it), its threshold is the 99th percentile of the device's own validation rows, and the test window is scored with the
shipped 2 s vote. The endpoint-novelty signal (live/profile.py) is scored beside it. Units are (capture, device) pairs; confidence
intervals resample the units (95%, 2000 draws). Writes artifacts/results_lab/docker_big.json.
"""
from __future__ import annotations

import argparse
import json

import numpy as np

from bcfl_ids.config import ARTIFACTS_DIR, BENIGN, CLASSES
from live.profile import EndpointProfile, endpoint_keys, windowed_count

K, W = 3, 5.0
CLEAN_S = 450.0   # normal rows count as clean only this long after the end of the previous attack (none before the first: all clean)
OUT = ARTIFACTS_DIR / "results_lab" / "docker_big.json"
SIGS = ("autoencoder", "novelty", "combined")


def intensity_class(v: float) -> str:
    return "full" if v >= 0.999 else f"{v:g}"


def unit_rows(seed: int):
    """Per device: packets sorted by time, labels, features split like live.docker_big, endpoint keys."""
    from live.docker_big import CAPTURES, COOLDOWN, DEVICES, WARMUP, load_truth
    from live.pcaptail import read_pcap_fast

    started, segs = load_truth(CAPTURES / f"s{seed}")
    pkts = list(read_pcap_fast(CAPTURES / f"s{seed}" / "lab.pcap"))
    addr: dict[str, int] = {}

    def ip(s: str) -> int:
        return addr.setdefault(s, len(addr) + 1)
    out = {}
    for k, (name, my_ip, _) in DEVICES.items():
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
        out[k] = {"t": t, "y": y, "keys": keys, "segs": [{"kind": s["kind"], "a": s["start"] - t0, "b": s["end"] - t0, "intensity": float(s.get("intensity", 1.0))} for s in mine]}
    return out


def score_unit(model, scale, thr: float, k: int, seed: int, rows: dict, frac_minutes: float) -> dict:
    from bcfl_ae.model import row_errors
    from experiments_ae.lab_eval import load_split
    from live.docker_big import ROWS, SPLITS
    from live.scoring import timed_vote
    from sklearn.metrics import roc_auc_score

    base = ROWS / f"s{seed}"
    r = rows[k]
    t, y, keys = r["t"], r["y"], r["keys"]
    lo, hi = SPLITS["train"]
    prof = EndpointProfile().fit(keys[(t >= lo) & (t < hi) & (y == BENIGN)])
    lo, hi = SPLITS["test"]
    m = (t >= lo) & (t < hi)
    x = np.asarray(load_split(k, "test", base)[0])
    assert len(x) == int(m.sum()), (len(x), int(m.sum()))
    tt, yy = t[m], y[m]
    e = row_errors(model, scale.apply(x))
    ae = timed_vote(tt, e > thr, 80, 2.0, 20)
    nov = windowed_count(tt, prof.novel(keys[m]), W) >= K
    al = {"autoencoder": ae, "novelty": nov, "combined": ae | nov}
    ben_all = yy == BENIGN
    # The extractor keeps statistics over the last minute, so "normal" rows soon after an attack still carry its state. Only rows at least
    # CLEAN_S seconds after the end of the previous attack (or before the first one) count as clean normal traffic.
    ends = np.array(sorted(s["b"] for s in r["segs"]))
    prev = np.where(np.searchsorted(ends, tt, side="right") > 0, tt - ends[np.maximum(np.searchsorted(ends, tt, side="right") - 1, 0)], np.inf)
    ben = ben_all & (prev >= CLEAN_S)
    gaps = np.diff(tt, prepend=tt[0])
    hours = max(float(gaps[ben].clip(max=5.0).sum()), 1.0) / 3600.0
    bins = {}
    for name, lo_, hi_ in (("0-30s", 0, 30), ("30-60s", 30, 60), ("60-120s", 60, 120), ("120s+", 120, np.inf)):
        sel = ben_all & (prev >= lo_) & (prev < hi_)
        bins[name] = {"rows": int(sel.sum()), "ae_alerts": int(al["autoencoder"][sel].sum())}
    u = {"seed": seed, "device": k, "train_minutes": frac_minutes, "benign_rows": int(ben.sum()), "normal_hours": hours, "benign_rows_all": int(ben_all.sum()),
         "benign_alerts": {s: int(al[s][ben].sum()) for s in SIGS}, "benign_alerts_all": {s: int(al[s][ben_all].sum()) for s in SIGS}, "since_attack": bins,
         "false_alert_onsets": {s: int((al[s] & ~np.concatenate([[False], al[s][:-1]]) & ben).sum()) for s in SIGS}, "windows": []}
    att = yy > 0
    u["auc"] = float(roc_auc_score(att[yy >= 0], e[yy >= 0])) if att.any() and ben.any() else None
    for s in r["segs"]:
        w = (tt >= s["a"]) & (tt < s["b"])
        if not w.any():
            continue
        u["windows"].append({"kind": s["kind"], "class": intensity_class(s["intensity"]), "packets": int(w.sum()),
                             **{f"{g}_alerted": int(al[g][w].sum()) for g in SIGS}, **{f"{g}_event": bool(al[g][w].any()) for g in SIGS}})
    return u


def run(fracs: list[float], seeds: list[int]) -> None:
    from bcfl_ae.data import load_ae_clients
    from bcfl_ae.detect import DetectParams
    from bcfl_ae.federated import ae_config, run_ae_simulation
    from experiments_ae.lab_ae import model_from
    from experiments_ae.lab_eval import load_split
    from live.docker_big import DEVICES, ROWS

    units = []
    for seed in seeds:
        rows = unit_rows(seed)
        base = ROWS / f"s{seed}"
        for k in DEVICES:
            x, y, t = load_split(k, "train", base)
            m = np.asarray(y) == BENIGN
            full_min = float((np.asarray(t)[m].max() - np.asarray(t)[m].min()) / 60.0) if m.any() else 0.0
            for frac in fracs:
                try:
                    c = load_ae_clients(frac, base=base, devices=[k])
                    r = run_ae_simulation(c, ae_config(defence="fedavg", rounds=20, seed=1, lr=1e-3, local_epochs=3), DetectParams(q=0.99, window=80), eval_split=None)
                    u = score_unit(model_from(r["weights"]), r["scale"], r["threshold"], k, seed, rows, round(frac * full_min, 1))
                except Exception as exc:          # a share too small to train on is a result, not a crash
                    print(json.dumps({"seed": seed, "device": k, "frac": frac, "failed": f"{type(exc).__name__}: {exc}"[:120]}), flush=True)
                    continue
                u["frac"] = frac
                units.append(u)
                print(json.dumps({"seed": seed, "device": k, "frac": frac, "minutes": u["train_minutes"], "benign_rows": u["benign_rows"], "ae_fp": u["benign_alerts"]["autoencoder"], "auc": u["auc"]}), flush=True)
                OUT.write_text(json.dumps({"units": units}, indent=1))


def boot(num: list[float], den: list[float], n: int = 2000, seed: int = 0) -> tuple[float, float, float]:
    num, den = np.asarray(num, float), np.asarray(den, float)
    est = num.sum() / max(den.sum(), 1e-12)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(num), size=(n, len(num)))
    d = den[idx].sum(1)
    v = np.where(d > 0, num[idx].sum(1) / np.maximum(d, 1e-12), np.nan)
    return float(est), float(np.nanpercentile(v, 2.5)), float(np.nanpercentile(v, 97.5))


def macro(values: list[float], n: int = 2000, seed: int = 0) -> tuple[float, float, float]:
    """Mean over (capture, device) units, so a device with 40,000 rows does not outweigh one with 200; 95% interval by resampling the units."""
    v = np.asarray(values, float)
    rng = np.random.default_rng(seed)
    m = v[rng.integers(0, len(v), size=(n, len(v)))].mean(1)
    return float(v.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def fpr_of(us: list[dict], sig: str) -> tuple[float, float, float]:
    return macro([u["benign_alerts"][sig] / u["benign_rows"] for u in us if u["benign_rows"] > 0])


def fa_of(us: list[dict], sig: str) -> tuple[float, float, float]:
    return macro([u["false_alert_onsets"][sig] / u["normal_hours"] for u in us if u["benign_rows"] > 0])


def report() -> None:
    units = json.loads(OUT.read_text())["units"]
    fr = sorted({u["frac"] for u in units})
    print(len(units), "(capture, device, train-share) records; train shares", fr)
    full = [u for u in units if u["frac"] == fr[-1]]
    summary = {"n_units_full": len(full)}

    def fmt(t):
        return f"{t[0]:.3f} ({t[1]:.3f} to {t[2]:.3f})"
    print("\nOnboarding: own normal traffic -> test (units = seed x device); autoencoder only")
    summary["onboarding"] = {}
    for f in fr:
        us = [u for u in units if u["frac"] == f]
        fpr = fpr_of(us, "autoencoder")
        evt = {c: boot([sum(w["autoencoder_event"] for w in u["windows"] if w["class"] == c) for u in us], [sum(1 for w in u["windows"] if w["class"] == c) for u in us]) for c in ("full", "0.2", "0.1", "0.05")}
        auc = [u["auc"] for u in us if u["auc"] is not None]
        fa = fa_of(us, "autoencoder")
        summary["onboarding"][str(f)] = {"minutes_mean": float(np.mean([u["train_minutes"] for u in us])), "auc": float(np.mean(auc)), "fpr": fpr, "false_alerts_per_hour": fa, "event_detection": evt}
        print(f"  share {f:4}: ~{np.mean([u['train_minutes'] for u in us]):5.1f} min | AUC {np.mean(auc):.3f} | FPR {fmt(fpr)} | false alerts/h {fa[0]:.1f} | events full {evt['full'][0]:.2f}, 0.2 {evt['0.2'][0]:.2f}, 0.1 {evt['0.1'][0]:.2f}, 0.05 {evt['0.05'][0]:.2f}")
    print("\nAll own normal training traffic: detector x attack intensity")
    summary["by_signal"] = {}
    for g in SIGS:
        fpr = fpr_of(full, g)
        fa = fa_of(full, g)
        row = {"fpr": fpr, "false_alerts_per_hour": fa}
        line = f"  {g:11} FPR {fmt(fpr)} | false alerts/h {fa[0]:.1f} ({fa[1]:.1f} to {fa[2]:.1f})"
        for c in ("full", "0.2", "0.1", "0.05"):
            sh = boot([sum(w[f"{g}_alerted"] for w in u["windows"] if w["class"] == c) for u in full], [sum(w["packets"] for w in u["windows"] if w["class"] == c) for u in full])
            ev = boot([sum(w[f"{g}_event"] for w in u["windows"] if w["class"] == c) for u in full], [sum(1 for w in u["windows"] if w["class"] == c) for u in full])
            row[c] = {"packet_share": sh, "event_rate": ev}
            line += f" | {c}: share {sh[0]:.2f} events {ev[0]:.2f} ({ev[1]:.2f}-{ev[2]:.2f})"
        summary["by_signal"][g] = row
        print(line)
    print("\nPer device (all training traffic): normal rows (3 captures), AE false-positive rate, AE false alerts per hour, AE event rate full / low-rate")
    summary["by_device"] = {}
    for k in sorted({u["device"] for u in full}):
        us = [u for u in full if u["device"] == k]
        ben = sum(u["benign_rows"] for u in us)
        fpr = sum(u["benign_alerts"]["autoencoder"] for u in us) / max(ben, 1)
        fa = sum(u["false_alert_onsets"]["autoencoder"] for u in us) / max(sum(u["normal_hours"] for u in us), 1e-9)
        evf = [w["autoencoder_event"] for u in us for w in u["windows"] if w["class"] == "full"]
        evl = [w["autoencoder_event"] for u in us for w in u["windows"] if w["class"] != "full"]
        summary["by_device"][str(k)] = {"benign_rows": ben, "fpr": fpr, "false_alerts_per_hour": fa, "event_full": float(np.mean(evf)) if evf else None, "event_low": float(np.mean(evl)) if evl else None}
        print(f"  device {k}: {ben:5d} rows | FPR {fpr:.3f} | {fa:5.1f}/h | events full {np.mean(evf):.2f} low {np.mean(evl):.2f}")
    print("\nNormal rows by time since the end of the previous attack (autoencoder false-positive rate, mean over units with rows there; all training traffic)")
    summary["since_attack"] = {}
    for name in ("0-30s", "30-60s", "60-120s", "120s+"):
        v = [u["since_attack"][name]["ae_alerts"] / u["since_attack"][name]["rows"] for u in full if u["since_attack"][name]["rows"] > 0]
        rows = sum(u["since_attack"][name]["rows"] for u in full)
        summary["since_attack"][name] = {"units": len(v), "rows": rows, "fpr_mean": float(np.mean(v)) if v else None}
        print(f"  {name:8} units {len(v):2d} rows {rows:6d} FPR {np.mean(v) if v else float('nan'):.3f}")
    (ARTIFACTS_DIR / "results_lab" / "docker_big_summary.json").write_text(json.dumps(summary, indent=1))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fracs", type=float, nargs="+", default=[0.05, 0.1, 0.25, 0.5, 1.0])
    ap.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
    ap.add_argument("--report", action="store_true")
    a = ap.parse_args()
    report() if a.report else run(a.fracs, a.seeds)
    if not a.report:
        report()


if __name__ == "__main__":
    main()

