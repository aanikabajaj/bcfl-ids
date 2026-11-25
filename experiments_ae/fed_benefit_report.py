"""Summarise the federation-benefit grid with confidence intervals.

Reads artifacts/results_lab/fb2_*.json (one file per device type, written by experiments_ae.fed_benefit) and prints, per amount of data
per site, the mean of each model and the PAIRED difference federated minus local with a 95% bootstrap interval over records
(repeat x device type), plus how often federated wins. Also a per-device-type table and how many sites were too small to train.
Writes artifacts/results_lab/fed_benefit_summary_<prefix>.json.  Run: python -m experiments_ae.fed_benefit_report [--prefix fb2_]
"""
from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path

import numpy as np

from bcfl_ids.config import ARTIFACTS_DIR

METRICS = ("auc", "detection_at_1pct_oracle_fpr", "detection", "false_positive_rate")
MODELS = ("local", "federated_3_sites", "federated_9_sites", "pooled_3_sites", "pooled_9_sites", "federated_9_sites_tuned1", "federated_9_sites_tuned5", "federated_9_sites_tuned1_owncal", "federated_9_sites_tuned5_owncal")


def boot(diff: np.ndarray, n: int = 5000, seed: int = 0) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    means = rng.choice(diff, size=(n, len(diff)), replace=True).mean(1)
    return float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))


def get(rec: dict, model: str, metric: str):
    v = rec.get(model)
    if not v or v.get("diverged"):
        return None
    return v.get(metric)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--prefix", default="fb2_")
    a = ap.parse_args()
    runs = []
    for f in sorted(glob.glob(str(ARTIFACTS_DIR / "results_lab" / f"{a.prefix}*.json"))):
        if f.endswith("summary.json"):
            continue
        runs += json.loads(Path(f).read_text(encoding="utf-8-sig"))["runs"]
    out = {"records": len(runs), "devices": sorted({r["device"] for r in runs}), "by_minutes": {}}
    print(len(runs), "records, device types", out["devices"])
    for m in sorted({r["minutes_per_site"] for r in runs}):
        sel = [r for r in runs if r["minutes_per_site"] == m]
        block = {"records": len(sel), "sites_too_small_to_train_mean": float(np.mean([r["sites_too_small_to_train"] for r in sel])),
                 "diverged": {k: int(sum(bool((r.get(k) or {}).get("diverged")) for r in sel)) for k in MODELS}, "means": {}, "paired_vs_local": {}}
        print(f"\n{m:g} min per site: {len(sel)} records; on average {block['sites_too_small_to_train_mean']:.1f} of 9 sites too small to train; diverged {block['diverged']}")
        for k in MODELS:
            block["means"][k] = {mt: (float(np.mean([get(r, k, mt) for r in sel if get(r, k, mt) is not None])) if any(get(r, k, mt) is not None for r in sel) else None) for mt in METRICS}
        for k in ("federated_3_sites", "federated_9_sites", "pooled_9_sites", "federated_9_sites_tuned1", "federated_9_sites_tuned5", "federated_9_sites_tuned1_owncal", "federated_9_sites_tuned5_owncal"):
            block["paired_vs_local"][k] = {}
            for mt in METRICS:
                pairs = [(get(r, k, mt), get(r, "local", mt)) for r in sel]
                pairs = [(x, y) for x, y in pairs if x is not None and y is not None]
                if len(pairs) < 5:
                    continue
                d = np.array([x - y for x, y in pairs])
                lo, hi = boot(d)
                block["paired_vs_local"][k][mt] = {"mean_difference": float(d.mean()), "ci95": [lo, hi], "records": len(d), "share_better": float((d > 0).mean() if mt != "false_positive_rate" else (d < 0).mean())}
        out["by_minutes"][str(m)] = block
        print(f"{'':20}" + "".join(f"{mt[:22]:>24}" for mt in METRICS))
        for k in MODELS:
            print(f"{k[:32]:32}" + "".join(f"{(block['means'][k][mt] if block['means'][k][mt] is not None else float('nan')):24.3f}" for mt in METRICS))
        for k, v in block["paired_vs_local"].items():
            for mt, s in v.items():
                print(f"  {k} minus local, {mt}: {s['mean_difference']:+.3f}  95% CI [{s['ci95'][0]:+.3f}, {s['ci95'][1]:+.3f}]  better in {s['share_better']:.0%} of {s['records']}")
        per = {}
        for d in sorted({r["device"] for r in sel}):
            ds = [r for r in sel if r["device"] == d]
            per[str(d)] = {k: get_mean(ds, k, "auc") for k in ("local", "federated_9_sites", "pooled_9_sites")}
        block["auc_by_device"] = per
        print("  AUC by device (local / fed9 / pooled9):", {d: tuple(None if v is None else round(v, 3) for v in x.values()) for d, x in per.items()})
    (ARTIFACTS_DIR / "results_lab" / f"fed_benefit_summary_{a.prefix.rstrip('_')}.json").write_text(json.dumps(out, indent=1))


def get_mean(rs, k, mt):
    v = [get(r, k, mt) for r in rs if get(r, k, mt) is not None]
    return float(np.mean(v)) if v else None


if __name__ == "__main__":
    main()
