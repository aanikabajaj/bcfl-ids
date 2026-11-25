"""Cut false alerts on noisy devices with a per-device confirmation delay.

An alert is only raised once the smoothed vote has stayed positive for `D` seconds. D is chosen per device on the validation
split as the smallest value that keeps false alerts under a budget per hour; the test split then shows what that costs in
detection. Writes artifacts/results_lab/false_alerts.json and prints a table.

Run: python -m experiments_ae.lab_false_alerts [--budget 6]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from bcfl_ids.config import ARTIFACTS_DIR, BENIGN, DEVICE_IDS
from experiments_ae.lab_eval import COOLDOWN, LAB_DIR, load_split
from live.scoring import ModelBundle, Scorer, timed_vote

DELAYS = (0.0, 2.0, 5.0, 10.0, 20.0, 40.0)


def confirm(times: np.ndarray, sm: np.ndarray, d: float) -> np.ndarray:
    """Alert state after a confirmation delay: a run of positive votes counts as an alert only from `d` seconds after it started."""
    if d <= 0 or not sm.any():
        return sm
    out = np.zeros_like(sm)
    n, i = len(sm), 0
    while i < n:
        if not sm[i]:
            i += 1
            continue
        j = i
        while j < n and sm[j]:
            j += 1
        k = int(np.searchsorted(times[i:j], times[i] + d))
        out[i + k : j] = True
        i = j
    return out


def confirm_adaptive(times: np.ndarray, sm: np.ndarray, ratio: np.ndarray, d: float, strong: float | None, win: int = 20, min_rows: int = 5) -> np.ndarray:
    """Like `confirm`, but a run of positive votes is alerted at once when it is clearly not marginal: the median of the last `win` rows'
    error divided by the threshold (`ratio`) has reached `strong` (after at least `min_rows` rows of the run). Weak runs still wait `d` seconds.
    Noisy devices raise false alerts that only just clear the threshold; a flood sits far above it."""
    if strong is None or d <= 0:
        return confirm(times, sm, d)
    out = np.zeros_like(sm)
    n, i = len(sm), 0
    while i < n:
        if not sm[i]:
            i += 1
            continue
        j = i
        while j < n and sm[j]:
            j += 1
        start = None
        for p in range(i, j):
            if times[p] - times[i] >= d or (p - i + 1 >= min_rows and np.median(ratio[max(i, p - win + 1) : p + 1]) >= strong):
                start = p
                break
        if start is not None:
            out[start:j] = True
        i = j
    return out


def stats_for(scorer: Scorer, vote_s: float, min_rows: int, window: int, split: str, d: int, delays=DELAYS) -> dict:
    x, y, t = load_split(d, split)
    x, y, t = np.asarray(x), np.asarray(y), np.asarray(t)
    errs = scorer.errors(x)
    sm0 = timed_vote(t, errs > scorer.threshold, window, vote_s, min_rows)
    segs = json.loads((LAB_DIR / f"device_{d}" / "segments.json").read_text())["segments"]
    lo, hi = float(t[0]), float(t[-1])
    busy = sum(min(s["end"] + COOLDOWN, hi) - max(s["start"], lo) for s in segs if s["start"] < hi and s["end"] + COOLDOWN > lo)
    quiet_h = max(hi - lo - busy, 1.0) / 3600.0
    out = {}
    for D in delays:
        sm = confirm(t, sm0, D)
        onsets = sm & ~np.concatenate([[False], sm[:-1]]) & (y == BENIGN)
        att = y > 0
        out[D] = {"false_alerts_per_hour": float(onsets.sum() / quiet_h), "detection": float(sm[att].mean()) if att.any() else None}
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--budget", type=float, default=6.0, help="false alerts per device per hour allowed on validation")
    ap.add_argument("--model", default=str(ARTIFACTS_DIR / "ae_lab"))
    a = ap.parse_args()
    bundle = ModelBundle.load(Path(a.model))
    scorer = Scorer(bundle)
    p = bundle.meta.get("params", {})
    vote_s, min_rows = float(p.get("vote_seconds", 2.0)), int(p.get("min_rows", 20))
    rows, chosen = [], {}
    for d in DEVICE_IDS:
        val = stats_for(scorer, vote_s, min_rows, bundle.window, "val", d)
        test = stats_for(scorer, vote_s, min_rows, bundle.window, "test", d)
        D = next((k for k in DELAYS if val[k]["false_alerts_per_hour"] <= a.budget), DELAYS[-1])
        chosen[str(d)] = D
        rows.append({"device": d, "chosen_delay_s": D, "val_fa_h_before": val[0.0]["false_alerts_per_hour"], "val_fa_h_after": val[D]["false_alerts_per_hour"],
                     "test_fa_h_before": test[0.0]["false_alerts_per_hour"], "test_fa_h_after": test[D]["false_alerts_per_hour"],
                     "test_detection_before": test[0.0]["detection"], "test_detection_after": test[D]["detection"]})
        print(json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in rows[-1].items()}), flush=True)

    def mean(k):
        return float(np.mean([r[k] for r in rows if r[k] is not None]))
    out = {"budget_fa_per_device_hour": a.budget, "chosen_delay_by_device": chosen, "per_device": rows,
           "mean": {k: mean(k) for k in ("test_fa_h_before", "test_fa_h_after", "test_detection_before", "test_detection_after")}}
    (ARTIFACTS_DIR / "results_lab" / "false_alerts.json").write_text(json.dumps(out, indent=1))
    # A copy of the model with the per-device confirmation delays in its metadata; EdgeAgent reads them. The original model is untouched.
    import shutil
    calm = ARTIFACTS_DIR / "ae_lab_calm"
    shutil.copytree(Path(a.model), calm, dirs_exist_ok=True)
    meta = json.loads((calm / "meta.json").read_text())
    meta.setdefault("params", {})["confirm_seconds"] = chosen
    (calm / "meta.json").write_text(json.dumps(meta, indent=1))
    print("wrote", calm)
    print(json.dumps(out["mean"], indent=1))


if __name__ == "__main__":
    main()
