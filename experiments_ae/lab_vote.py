"""Choose the smoothing vote for the lab model on the VALIDATION split, then report test and stealth with it.

The autoencoder and its threshold are fixed (artifacts/ae_lab). Only the vote changes: a row-count vote (as in the dataset
experiments) against a time-aware vote that looks at the last few seconds, which is what matters on a device that sends
a packet every few seconds.
"""
from __future__ import annotations

import itertools
import json

import numpy as np
import torch

from bcfl_ids.scaler import Scale
from live.scoring import ModelBundle

from .lab_ae import AE_LAB, OUT, model_from
from .lab_eval import evaluate_lab


def main() -> None:
    b = ModelBundle.load(AE_LAB)
    model, scale = model_from(torch.from_numpy(np.asarray(b.weights, dtype=np.float32))), Scale(b.mean, b.std)
    rows = []
    base = evaluate_lab(model, scale, b.threshold, 80, "val")
    rows.append({"vote": "rows", "window": 80, "seconds": None, "min_rows": 1, "detection": base["smoothed"]["detection_rate"], "fpr": base["smoothed"]["false_positive_rate"],
                 "false_alerts_per_hour": base["false_alerts_per_hour_per_device"], "mcc": base["smoothed"]["mcc"]})
    for seconds, min_rows in itertools.product((1.0, 2.0, 5.0, 10.0), (1, 5, 10, 20)):
        ev = evaluate_lab(model, scale, b.threshold, 80, "val", vote_seconds=seconds, min_rows=min_rows)
        s = ev["smoothed"]
        rows.append({"vote": "timed", "window": 80, "seconds": seconds, "min_rows": min_rows, "detection": s["detection_rate"], "fpr": s["false_positive_rate"],
                     "false_alerts_per_hour": ev["false_alerts_per_hour_per_device"], "mcc": s["mcc"]})
    for r in rows:
        r["score"] = r["detection"] - 5 * r["fpr"] - 0.002 * r["false_alerts_per_hour"]
        print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()}, flush=True)
    best = max(rows, key=lambda r: r["score"])
    print("best", best)
    chosen = {"window": 80, "vote_seconds": best["seconds"], "min_rows": best["min_rows"]} if best["vote"] == "timed" else {"window": 80, "vote_seconds": None, "min_rows": 1}
    final = {k: evaluate_lab(model, scale, b.threshold, 80, k, vote_seconds=chosen["vote_seconds"], min_rows=chosen["min_rows"]) for k in ("val", "test", "stealth")}
    (OUT / "vote_lab.json").write_text(json.dumps({"selection": "validation split only; score = detection - 5 x FPR - 0.002 x false alerts per hour per device",
                                                   "rows": rows, "chosen": chosen, "results": final}, indent=1, default=float))
    meta = json.loads((AE_LAB / "meta.json").read_text())
    meta["params"] = {**meta.get("params", {}), "vote_seconds": chosen["vote_seconds"], "min_rows": chosen["min_rows"]}
    meta["test"] = {"auc": final["test"]["auc"], "smoothed": {k: v for k, v in final["test"]["smoothed"].items() if k != "per_family_detection"}}
    (AE_LAB / "meta.json").write_text(json.dumps(meta, indent=1, default=float))
    t = final["test"]
    print("test", {k: round(v, 4) for k, v in t["smoothed"].items() if isinstance(v, float)}, "delays", t["delay_summary"], "false alerts/h/device", t["false_alerts_per_hour_per_device"])
    print("per family", {k: round(v, 3) for k, v in t["smoothed"]["per_family_detection"].items()})
    print("per device", {k: (round(v["detection_rate"], 3), round(v["false_positive_rate"], 3), round(v["false_alerts_per_hour"], 1)) for k, v in t["per_device"].items()})
    s = final["stealth"]
    print("stealth", {k: round(v, 4) for k, v in s["smoothed"].items() if isinstance(v, float)}, s["delay_summary"])


if __name__ == "__main__":
    main()
