"""What does the confirmation delay cost per attack, not per row?

`experiments_ae/lab_false_alerts.py` reported attack-row detection (70% -> 62%; the noisy baby monitor 72% -> 29%). A delay of D seconds
removes the first D seconds of every alert, so rows are lost even when the attack is still noticed. Here every attack window in the test
split is one event: was an alert (after the delay) raised inside it, and how many seconds after the attack began?

Per device and delay: events noticed, median and 90th-percentile time to the first alert, false alerts per hour. Also the delay the
validation rule picked (`--budget`), with the share of events noticed under it. Writes artifacts/results_lab/delay_events.json.

Run: python -m experiments_ae.lab_delay_events [--budget 6]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from bcfl_ids.config import ARTIFACTS_DIR, BENIGN, DEVICE_IDS
from experiments_ae.lab_eval import COOLDOWN, LAB_DIR, load_split
from experiments_ae.lab_false_alerts import DELAYS, confirm
from live.scoring import ModelBundle, Scorer, timed_vote


def events(scorer: Scorer, vote_s: float, min_rows: int, window: int, split: str, d: int) -> dict:
    x, y, t = (np.asarray(a) for a in load_split(d, split))
    sm0 = timed_vote(t, scorer.errors(x) > scorer.threshold, window, vote_s, min_rows)
    segs = [s for s in json.loads((LAB_DIR / f"device_{d}" / "segments.json").read_text())["segments"] if t[0] <= s["start"] < t[-1]]
    lo, hi = float(t[0]), float(t[-1])
    busy = sum(min(s["end"] + COOLDOWN, hi) - max(s["start"], lo) for s in segs)
    quiet_h = max(hi - lo - busy, 1.0) / 3600.0
    out = {}
    for D in DELAYS:
        sm = confirm(t, sm0, D)
        onsets = sm & ~np.concatenate([[False], sm[:-1]]) & (y == BENIGN)
        lat, seen = [], 0
        for s in segs:
            w = (t >= s["start"]) & (t < s["end"])
            if not w.any():
                continue
            hit = np.flatnonzero(sm & w)
            seen += bool(len(hit))
            lat.append(float(t[hit[0]] - s["start"]) if len(hit) else None)
        out[D] = {"events": len(lat), "noticed": seen, "latencies": lat, "false_alerts_per_hour": float(onsets.sum() / quiet_h),
                  "row_detection": float(sm[y > 0].mean()) if (y > 0).any() else None}
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--budget", type=float, default=6.0)
    ap.add_argument("--model", default=str(ARTIFACTS_DIR / "ae_lab"))
    a = ap.parse_args()
    bundle = ModelBundle.load(Path(a.model))
    scorer = Scorer(bundle)
    p = bundle.meta.get("params", {})
    vote_s, min_rows = float(p.get("vote_seconds", 2.0)), int(p.get("min_rows", 20))
    rows, tot = [], {D: {"events": 0, "noticed": 0} for D in DELAYS}
    for d in DEVICE_IDS:
        val = events(scorer, vote_s, min_rows, bundle.window, "val", d)
        test = events(scorer, vote_s, min_rows, bundle.window, "test", d)
        chosen = next((D for D in DELAYS if val[D]["false_alerts_per_hour"] <= a.budget), DELAYS[-1])
        r = {"device": d, "chosen_delay_s": chosen, "by_delay": {}}
        for D in DELAYS:
            t_ = test[D]
            lat = [v for v in t_["latencies"] if v is not None]
            r["by_delay"][str(D)] = {"events": t_["events"], "noticed": t_["noticed"], "median_latency_s": float(np.median(lat)) if lat else None,
                                     "p90_latency_s": float(np.percentile(lat, 90)) if lat else None, "false_alerts_per_hour": t_["false_alerts_per_hour"], "row_detection": t_["row_detection"]}
            tot[D]["events"] += t_["events"]; tot[D]["noticed"] += t_["noticed"]
        rows.append(r)
        c0, c1 = r["by_delay"]["0.0"], r["by_delay"][str(chosen)]
        print(f"device {d}: delay {chosen:>4g} s | attacks noticed {c0['noticed']}/{c0['events']} -> {c1['noticed']}/{c1['events']} | median time to alert {c0['median_latency_s']} -> {c1['median_latency_s']} s"
              f" | row detection {c0['row_detection']:.2f} -> {c1['row_detection']:.2f} | false alerts/h {c0['false_alerts_per_hour']:.1f} -> {c1['false_alerts_per_hour']:.1f}", flush=True)
    print("\nAll devices, fixed delay for every device:")
    for D in DELAYS:
        print(f"  {D:>4g} s: attacks noticed {tot[D]['noticed']}/{tot[D]['events']} = {tot[D]['noticed'] / max(tot[D]['events'], 1):.2f}")
    (ARTIFACTS_DIR / "results_lab" / "delay_events.json").write_text(json.dumps({"budget": a.budget, "per_device": rows, "fixed_delay_totals": {str(k): v for k, v in tot.items()}}, indent=1))


if __name__ == "__main__":
    main()
