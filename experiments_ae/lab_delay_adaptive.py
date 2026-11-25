"""Can a confirmation delay keep its false-alert saving without losing attacks? Delay only the weak alerts.

`lab_delay_events.py` showed the plain delay (5 s on device 1, 10 s on the noisy baby monitor, device 4) removes false alerts but, for
device 4, loses 6 of its 16 noticed attacks. Here an alert is raised at once when the median error of the last 20 rows is at least `strong` times
the threshold, and after the delay otherwise (`confirm_adaptive`). For each device the (delay, strong) pair is chosen on the validation split:
among the pairs with false alerts per hour at or under the budget, the one that notices most validation attacks (ties: shorter delay, then
higher `strong` is not preferred: lower strong first). The test split then shows what it costs per attack.

Run: python -m experiments_ae.lab_delay_adaptive [--budget 6]     Writes artifacts/results_lab/delay_adaptive.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from bcfl_ids.config import ARTIFACTS_DIR, BENIGN, DEVICE_IDS
from experiments_ae.lab_eval import COOLDOWN, LAB_DIR, load_split
from experiments_ae.lab_false_alerts import DELAYS, confirm_adaptive
from live.scoring import ModelBundle, Scorer, timed_vote

STRONG = (None, 1.5, 2.0, 3.0, 5.0, 10.0)


def prepare(scorer: Scorer, vote_s: float, min_rows: int, window: int, split: str, d: int) -> dict:
    x, y, t = (np.asarray(a) for a in load_split(d, split))
    e = scorer.errors(x)
    segs = [s for s in json.loads((LAB_DIR / f"device_{d}" / "segments.json").read_text())["segments"] if t[0] <= s["start"] < t[-1]]
    lo, hi = float(t[0]), float(t[-1])
    busy = sum(min(s["end"] + COOLDOWN, hi) - max(s["start"], lo) for s in segs)
    return {"t": t, "y": y, "sm": timed_vote(t, e > scorer.threshold, window, vote_s, min_rows), "ratio": e / scorer.threshold, "segs": segs, "quiet_h": max(hi - lo - busy, 1.0) / 3600.0}


def measure(p: dict, D: float, strong) -> dict:
    sm = confirm_adaptive(p["t"], p["sm"], p["ratio"], D, strong)
    onsets = sm & ~np.concatenate([[False], sm[:-1]]) & (p["y"] == BENIGN)
    lat, noticed = [], 0
    for s in p["segs"]:
        w = (p["t"] >= s["start"]) & (p["t"] < s["end"])
        if not w.any():
            continue
        hit = np.flatnonzero(sm & w)
        noticed += bool(len(hit))
        lat.append(float(p["t"][hit[0]] - s["start"]) if len(hit) else None)
    ok = [v for v in lat if v is not None]
    return {"events": len(lat), "noticed": noticed, "median_latency_s": float(np.median(ok)) if ok else None, "false_alerts_per_hour": float(onsets.sum() / p["quiet_h"]),
            "row_detection": float(sm[p["y"] > 0].mean()) if (p["y"] > 0).any() else None}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--budget", type=float, default=6.0)
    ap.add_argument("--model", default=str(ARTIFACTS_DIR / "ae_lab"))
    a = ap.parse_args()
    bundle = ModelBundle.load(Path(a.model))
    scorer = Scorer(bundle)
    prm = bundle.meta.get("params", {})
    vote_s, min_rows = float(prm.get("vote_seconds", 2.0)), int(prm.get("min_rows", 20))
    rows, chosen_plain, chosen_adapt = [], {}, {}
    tot = {k: [0, 0] for k in ("none", "plain", "adaptive")}
    for d in DEVICE_IDS:
        val = prepare(scorer, vote_s, min_rows, bundle.window, "val", d)
        test = prepare(scorer, vote_s, min_rows, bundle.window, "test", d)
        plain = next((D for D in DELAYS if measure(val, D, None)["false_alerts_per_hour"] <= a.budget), DELAYS[-1])
        best = None
        for D in DELAYS:
            for s in STRONG:
                m = measure(val, D, s)
                if m["false_alerts_per_hour"] > a.budget:
                    continue
                key = (m["noticed"], -D, -(s or 0.0))        # most validation attacks noticed; then the shorter delay; then the lower `strong`
                if best is None or key > best[0]:
                    best = (key, D, s)
        _, D2, s2 = best if best else (None, DELAYS[-1], None)
        r = {"device": d, "plain": {"delay_s": plain, **measure(test, plain, None)}, "adaptive": {"delay_s": D2, "strong": s2, **measure(test, D2, s2)}, "none": measure(test, 0.0, None)}
        rows.append(r)
        chosen_plain[str(d)] = plain
        chosen_adapt[str(d)] = {"delay_s": D2, "strong": s2}
        for k in tot:
            tot[k][0] += r[k]["noticed"]; tot[k][1] += r[k]["events"]
        n, pl, ad = r["none"], r["plain"], r["adaptive"]
        print(f"device {d}: noticed none {n['noticed']}/{n['events']} | plain D={pl['delay_s']:g}: {pl['noticed']} (fa/h {pl['false_alerts_per_hour']:.1f}, median {pl['median_latency_s']}) | adaptive D={ad['delay_s']:g} strong={ad['strong']}: {ad['noticed']} (fa/h {ad['false_alerts_per_hour']:.1f}, median {ad['median_latency_s']})", flush=True)
    print({k: f"{v[0]}/{v[1]} = {v[0] / max(v[1], 1):.3f}" for k, v in tot.items()})
    (ARTIFACTS_DIR / "results_lab" / "delay_adaptive.json").write_text(json.dumps({"budget": a.budget, "per_device": rows, "totals": tot, "chosen_plain": chosen_plain, "chosen_adaptive": chosen_adapt}, indent=1))


if __name__ == "__main__":
    main()
