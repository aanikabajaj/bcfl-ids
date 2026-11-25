"""Can a dishonest site move the federation's alarm threshold? Voted mean against the pooled rule, with and without trimming.

The federated model is fixed (as in threshold_rules.py). k of the 9 sites report doctored error statistics instead of their real ones:

  inflate   every error multiplied by 10 (threshold up: attacks slip under it)
  deflate   every error multiplied by 0.1 (threshold down: normal traffic is flagged)
  extreme   every error reported at the top of the range (the crudest way to push a threshold up)

Rules, each turning the (partly doctored) reports into one threshold, optionally limited to the coordinator's guard band
(0.5x to 2x of the threshold the model was validated with, taken here as the honest voted threshold):

  voted           mean of the sites' 99th percentiles (untrimmed)
  voted_trim1     the same after dropping the lowest and highest site
  pooled          99.5th percentile of all sites' errors together
  pooled_trim1    the same after dropping the lowest and highest site (by their own 99th percentile)
  pooled_trim2    two from each end

Tested on a new site, tail-free of the cheaters: detection (share of attack rows alerted) and false-positive rate, with the 2 s vote.

Run: python -m experiments_ae.threshold_poison --het 1 --repeats 4 --name tp1
Report: python -m experiments_ae.threshold_poison --report tp1
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from bcfl_ae.detect import HIST_EDGES, DetectParams, agree_threshold
from bcfl_ae.model import row_errors
from bcfl_ids.config import ARTIFACTS_DIR
from experiments_ae.fed_benefit import MIN_ROWS, client, site_rows, test_stream, train
from experiments_ae.threshold_rules import evaluate

ATTACKS = ("inflate", "deflate", "extreme")
RULES = {"voted": (DetectParams(), 0), "voted_trim1": (DetectParams(), 1), "pooled": (DetectParams(method="pooled", q=0.995), 0),
         "pooled_trim1": (DetectParams(method="pooled", q=0.995, trim_sites=1), 0), "pooled_trim2": (DetectParams(method="pooled", q=0.995, trim_sites=2), 0)}


def stats_of(e: np.ndarray) -> dict:
    return {"mean": float(e.mean()), "std": float(e.std()), "q": {"0.99": float(np.quantile(e, 0.99))}, "n": len(e),
            "hist": np.histogram(np.clip(e, HIST_EDGES[0], HIST_EDGES[-1] * 0.999999), bins=HIST_EDGES)[0].tolist()}


def doctor(e: np.ndarray, how: str) -> np.ndarray:
    return {"inflate": e * 10.0, "deflate": e * 0.1, "extreme": np.full_like(e, 5000.0)}[how]


def thresholds(errs: list[np.ndarray], honest_voted: float, how: str, k: int) -> dict:
    out = {}
    lo, hi = 0.5 * honest_voted, 2.0 * honest_voted
    reported = [stats_of(doctor(e, how) if i < k else e) for i, e in enumerate(errs)]       # the first k sites cheat
    for name, (p, trim) in RULES.items():
        th = agree_threshold(reported, p, trim or None)
        out[name] = th
        out[name + "+band"] = float(min(max(th, lo), hi))
    return out


def run(a) -> None:
    runs = []
    for d in a.devices:
        for rep in range(a.repeats):
            rows = {s: site_rows(d, 100 * rep + s + 1, a.minutes, a.het) for s in range(a.sites)}
            use = [s for s in range(a.sites) if len(rows[s]) >= MIN_ROWS]
            if len(use) < 5:
                continue
            cs = [client(i + 1, rows[s], rep + s) for i, s in enumerate(use)]
            model, scale, voted = train(cs, rep)
            errs = [row_errors(model, scale.apply(c.x_val_benign)) for c in cs]
            honest = thresholds(errs, voted, "inflate", 0)                                  # no cheater: the reference thresholds
            test = test_stream(d, 5000 + rep, het=a.het)
            thr = {f"{r}|none|0": t for r, t in honest.items()}
            for how in ATTACKS:
                for k in (1, 2, 3):
                    for r, t in thresholds(errs, honest["voted"], how, k).items():
                        thr[f"{r}|{how}|{k}"] = t
            res = evaluate(model, scale, thr, test)
            runs.append({"device": d, "repeat": rep, "het": a.het, "sites_used": len(use), "results": res})
            print(json.dumps({"device": d, "repeat": rep, "voted_clean": res["voted|none|0"]["threshold"]}), flush=True)
            (ARTIFACTS_DIR / "results_lab" / f"{a.name}.json").write_text(json.dumps({"runs": runs}, indent=1))


def report(prefix: str) -> None:
    runs = []
    for f in sorted((ARTIFACTS_DIR / "results_lab").glob(f"{prefix}*.json")):
        if "summary" not in f.name:
            runs += json.loads(f.read_text(encoding="utf-8-sig"))["runs"]
    print(len(runs), "records")
    keys = list(runs[0]["results"])
    out = {}
    for rule in [*RULES, *[r + "+band" for r in RULES]]:
        for how in ("none", *ATTACKS):
            for k in ((0,) if how == "none" else (1, 2, 3)):
                key = f"{rule}|{how}|{k}"
                if key not in keys:
                    continue
                v = [r["results"][key] for r in runs]
                out[key] = {"threshold": float(np.mean([x["threshold"] for x in v])), "detection": float(np.mean([x["detection"] for x in v])), "fpr": float(np.mean([x["false_positive_rate"] for x in v]))}
    for rule in [*RULES, *[r + "+band" for r in RULES]]:
        print(f"\n{rule}")
        for how in ("none", *ATTACKS):
            for k in ((0,) if how == "none" else (1, 2, 3)):
                s = out.get(f"{rule}|{how}|{k}")
                if s:
                    print(f"  {how:8} k={k}  thr {s['threshold']:8.2f}  det {s['detection']:.2f}  fpr {s['fpr']:.3f}")
    (ARTIFACTS_DIR / "results_lab" / f"threshold_poison_summary_{prefix}.json").write_text(json.dumps(out, indent=1))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--devices", type=int, nargs="*", default=[4, 5, 6, 7, 8])
    ap.add_argument("--het", type=float, default=1.0)
    ap.add_argument("--minutes", type=float, default=3.0)
    ap.add_argument("--sites", type=int, default=9)
    ap.add_argument("--repeats", type=int, default=4)
    ap.add_argument("--name", default="tp")
    ap.add_argument("--report", default="")
    a = ap.parse_args()
    report(a.report) if a.report else run(a)


if __name__ == "__main__":
    main()
