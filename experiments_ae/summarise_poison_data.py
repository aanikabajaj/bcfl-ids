"""Summary of experiments_ae/poison_data_defence.py next to the grid baselines (fedavg, proposed). Mean over seeds of detection rate, false-positive rate
and the share of honest/attacker updates rejected. Prints a table and writes artifacts/results_ae/poison_data_summary.json."""
from __future__ import annotations

import json
from collections import defaultdict

import numpy as np

from .common import RESULTS_AE


def rows(path, variant_of):
    out = []
    for line in path.read_text().splitlines():
        r = json.loads(line); c = r["config"]
        out.append((variant_of(r), c["attack"], c["n_attackers"], c["seed"], r["final"]["smoothed"]["detection_rate"], r["final"]["smoothed"]["false_positive_rate"], r["false_reject_rate"], r["attacker_reject_rate"]))
    return out


def main() -> None:
    data = rows(RESULTS_AE / "poison_data.jsonl", lambda r: r["variant"])
    for r in rows(RESULTS_AE / "grid.jsonl", lambda r: {"fedavg": "fedavg", "proposed": "proposed"}.get(r["config"]["defence"], "")):
        if r[0]:
            data.append(r)
    agg = defaultdict(list)
    for v, at, n, sd, det, fpr, fr, ar in data:
        agg[(at, n, v)].append((det, fpr, fr, ar))
    order = ["fedavg", "proposed", "t125", "t110", "t110a", "o100", "o110"]
    summary = {}
    print("attack/n | " + " | ".join(f"{v} det/fpr/atk-rej" for v in order))
    for at in ("none", "label_flip", "targeted_evasion", "scaling", "adaptive_gate"):
        for n in ((0,) if at == "none" else (1, 2, 3, 4)):
            cells = []
            for v in order:
                x = agg.get((at, n, v))
                if not x:
                    cells.append("-"); continue
                m = np.mean([[a if a is not None else np.nan for a in row] for row in x], axis=0)
                summary[f"{at}/{n}/{v}"] = {"detection": float(m[0]), "fpr": float(m[1]), "honest_rejected": float(m[2]), "attacker_rejected": None if np.isnan(m[3]) else float(m[3]), "seeds": len(x)}
                cells.append(f"{m[0]:.2f}/{m[1]:.3f}/" + ("-" if np.isnan(m[3]) else f"{m[3]:.2f}") + f" (hon-rej {m[2]:.2f})")
            print(f"{at}/{n} | " + " | ".join(cells))
    (RESULTS_AE / "poison_data_summary.json").write_text(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
