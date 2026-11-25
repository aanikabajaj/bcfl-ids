"""Which threshold rule should a federation ship?

The federated model is fixed; only the alarm threshold changes. The sites' held-back normal rows give each site a set of errors under the
federated model. Rules turn those into one threshold:

  voted         trimmed mean of the sites' 99th percentiles (what the coordinator does today)
  median_q99    median of the sites' 99th percentiles
  mean_q99      plain mean of the sites' 99th percentiles
  max_q99       the largest 99th percentile of any site (cautious: no site is below it)
  pooled_q99    99th percentile of all sites' errors together
  pooled_q995   99.5th percentile pooled
  pooled_q999   99.9th percentile pooled
  max_q999      the largest 99.9th percentile of any site
  voted_x1.5    the voted threshold times 1.5
  voted_x2      the voted threshold times 2
  own_q99       the 99th percentile of the tested site's own few minutes under the federated model (own-site test only; for an unseen site,
                the new site's own few minutes)

Each rule is tested on (1) an unseen site and (2) the sites' own later traffic, at three levels of difference between sites, with the same
settings as experiments_ae/fed_benefit.py (3 minutes per site, 9 sites). A good rule gives a false-positive rate that is low AND does
not vary from site to site, while losing as little detection as it must.

Run: python -m experiments_ae.threshold_rules --devices 4 --het 2 --repeats 6 --name thr2_4
Report: python -m experiments_ae.threshold_rules --report thr2_
"""
from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path

import numpy as np

from bcfl_ae.model import row_errors
from bcfl_ids.config import ARTIFACTS_DIR, BENIGN
from experiments_ae.fed_benefit import MIN_ROWS, client, site_rows, test_stream, train
from live.scoring import timed_vote

RULES = ("voted", "median_q99", "mean_q99", "max_q99", "pooled_q99", "pooled_q995", "pooled_q999", "max_q999", "voted_x1.5", "voted_x2", "own_q99")


def thresholds(model, scale, vals: list[np.ndarray], voted: float, own: np.ndarray | None) -> dict:
    errs = [row_errors(model, scale.apply(v)) for v in vals]
    q = lambda e, p: float(np.quantile(e, p))
    pooled = np.concatenate(errs)
    out = {"voted": voted, "median_q99": float(np.median([q(e, .99) for e in errs])), "mean_q99": float(np.mean([q(e, .99) for e in errs])),
           "max_q99": max(q(e, .99) for e in errs), "pooled_q99": q(pooled, .99), "pooled_q995": q(pooled, .995), "pooled_q999": q(pooled, .999),
           "max_q999": max(q(e, .999) for e in errs), "voted_x1.5": voted * 1.5, "voted_x2": voted * 2.0}
    if own is not None and len(own):
        out["own_q99"] = q(row_errors(model, scale.apply(own)), .99)
    return out


def evaluate(model, scale, thr: dict, test) -> dict:
    """Detection, false-positive rate and false alerts per hour of normal traffic, for every threshold, from one pass over the test stream."""
    x, y, t, keep = test
    e = row_errors(model, scale.apply(x))
    ben, att = keep & (y == BENIGN), keep & (y > 0)
    gaps = np.diff(t, prepend=t[0])
    normal_hours = max(float(gaps[ben].clip(max=5.0).sum()), 1.0) / 3600.0       # gaps over 5 s do not count as normal observation time
    out = {}
    for name, th in thr.items():
        sm = timed_vote(t, e > th, 80, 2.0, 20)
        onsets = sm & ~np.concatenate([[False], sm[:-1]]) & ben
        out[name] = {"threshold": float(th), "detection": float(sm[att].mean()), "false_positive_rate": float(sm[ben].mean()), "false_alerts_per_hour": float(onsets.sum() / normal_hours)}
    return out


def run(a) -> None:
    runs = []
    for d in a.devices:
        for rep in range(a.first_repeat, a.repeats):
            rows = {s: site_rows(d, 100 * rep + s + 1, a.minutes, a.het) for s in range(a.sites)}
            use = [s for s in range(a.sites) if len(rows[s]) >= MIN_ROWS]
            if len(use) < 3:
                continue
            cs = [client(i + 1, rows[s], rep + s) for i, s in enumerate(use)]
            model, scale, voted = train(cs, rep)
            vals = [c.x_val_benign for c in cs]
            # unseen site: the models never saw it; the new site's own few minutes feed the own_q99 rule
            unseen = test_stream(d, 5000 + rep, het=a.het)
            own_new = site_rows(d, 9000 + rep, a.minutes, a.het, param_seed=5000 + rep)
            rec = {"device": d, "repeat": rep, "het": a.het, "sites_used": len(use), "unseen": evaluate(model, scale, thresholds(model, scale, vals, voted, own_new), unseen)}
            # own sites: tested on their own later traffic
            per = []
            for i, s in enumerate(use[:3]):
                tst = test_stream(d, 6000 + 100 * rep + s, het=a.het, param_seed=100 * rep + s + 1)
                per.append(evaluate(model, scale, thresholds(model, scale, vals, voted, cs[i].x_val_benign), tst))
            rec["own"] = {r: {k: float(np.mean([p[r][k] for p in per])) for k in per[0][r]} for r in per[0]}
            runs.append(rec)
            print(json.dumps({"device": d, "repeat": rep, "unseen_voted": rec["unseen"]["voted"], "own_voted": rec["own"]["voted"]}), flush=True)
            (ARTIFACTS_DIR / "results_lab" / f"{a.name}.json").write_text(json.dumps({"runs": runs}, indent=1))


def report(prefix: str) -> None:
    runs = []
    for f in sorted(glob.glob(str(ARTIFACTS_DIR / "results_lab" / f"{prefix}*.json"))):
        if "summary" not in f:
            runs += json.loads(Path(f).read_text(encoding="utf-8-sig"))["runs"]
    out = {"records": len(runs)}
    print(len(runs), "records, devices", sorted({r["device"] for r in runs}))
    for mode in ("unseen", "own"):
        print(f"\n{mode} site; per rule: mean threshold | detection | false-positive rate (mean / median / 90th pct) | share of records with FPR <= 5% | false alerts per hour")
        out[mode] = {}
        for rule in RULES:
            v = [r[mode][rule] for r in runs if rule in r[mode]]
            if not v:
                continue
            fpr = np.array([x["false_positive_rate"] for x in v])
            s = {"records": len(v), "threshold": float(np.mean([x["threshold"] for x in v])), "detection": float(np.mean([x["detection"] for x in v])), "fpr_mean": float(fpr.mean()),
                 "fpr_median": float(np.median(fpr)), "fpr_p90": float(np.quantile(fpr, 0.9)), "share_fpr_le_5pct": float((fpr <= 0.05).mean()), "false_alerts_per_hour": float(np.mean([x["false_alerts_per_hour"] for x in v]))}
            out[mode][rule] = s
            print(f"  {rule:12} thr {s['threshold']:6.2f} | det {s['detection']:.2f} | fpr {s['fpr_mean']:.3f} / {s['fpr_median']:.3f} / {s['fpr_p90']:.3f} | {s['share_fpr_le_5pct']:.0%} | {s['false_alerts_per_hour']:.0f}/h")
    (ARTIFACTS_DIR / "results_lab" / f"threshold_summary_{prefix.rstrip('_')}.json").write_text(json.dumps(out, indent=1))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--devices", type=int, nargs="*", default=[4, 5, 6, 7, 8])
    ap.add_argument("--het", type=float, default=0.0)
    ap.add_argument("--minutes", type=float, default=3.0)
    ap.add_argument("--sites", type=int, default=9)
    ap.add_argument("--repeats", type=int, default=6)
    ap.add_argument("--first-repeat", type=int, default=0)
    ap.add_argument("--name", default="thr")
    ap.add_argument("--report", default="")
    a = ap.parse_args()
    if a.report:
        report(a.report)
    else:
        run(a)


if __name__ == "__main__":
    main()
