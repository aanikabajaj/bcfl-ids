"""Which alert rule catches an attacker that stays under the vote's 20-rows-in-2-s minimum, and what does it cost?

Original model, no drift, all 9 lab devices, one hour per run; the attacker starts at 10 minutes. Traffic is scored once and every rule is applied to
the same flags. Conditions: normal traffic with the lab's random attacks; the same with varied churn; with the spread attacker at 30, 12 and 6 new
endpoints a minute. Seeds are given on the command line, so a rule can be chosen on some seeds and reported on others.

    python -m experiments_ae.slow_vote_sweep 201 202 203
"""
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from bcfl_ids.config import DEVICE_IDS
from bcfl_ids.data import signed_log
from live.extractor import FeatureExtractor
from live.scoring import ModelBundle, Scorer, TimedVote
from live.sources import STEADY, EndlessSource

# name -> (minimum rows of the 2 s vote, second vote (seconds, minimum rows) or None). An alert is raised when either vote raises one.
RULES = {"as now (2 s, 20 rows)": (20, None), "2 s, 10 rows": (10, None), "2 s, 5 rows": (5, None),
         "+ 10 s, 20 rows": (20, (10.0, 20)), "+ 30 s, 20 rows": (20, (30.0, 20)), "+ 60 s, 30 rows": (20, (60.0, 30))}
CONDITIONS = {"normal": {}, "churn": {"churn": 120, "churn_style": "varied"}, "slow30": {"steady": 30.0}, "slow12": {"steady": 12.0}, "slow6": {"steady": 6.0}}
START, END = 600.0, 3600.0
SLOW_WINDOW_ROWS = 100_000   # the second vote is bounded by time only


def job(args):
    import torch
    torch.set_num_threads(1)
    device, seed, cond = args
    bundle = ModelBundle.load(Path("artifacts/ae_lab"))
    pkts, y = EndlessSource(device, seed, steady_from=START, **CONDITIONS[cond]).pop(END)
    flags = Scorer(bundle).errors(signed_log(FeatureExtractor().process(pkts)).astype(np.float32)) > bundle.threshold
    t = np.array([p.t for p in pkts])
    out = {}
    for name, (min_rows, slow) in RULES.items():
        alert = TimedVote(bundle.window, 2.0, min_rows).push_many(t, flags)
        if slow:
            alert = alert | TimedVote(SLOW_WINDOW_ROWS, *slow).push_many(t, flags)
        normal, attack, mine = y == 0, y > 0, y == STEADY
        onsets = int((alert & ~np.concatenate([[False], alert[:-1]]) & normal).sum())
        first = float(t[mine & alert][0] - START) if (mine & alert).any() else None
        out[name] = {"normal": (int((alert & normal).sum()), int(normal.sum())), "attack": (int((alert & attack).sum()), int(attack.sum())),
                     "slow": (int((alert & mine).sum()), int(mine.sum())), "onsets": onsets, "first": first}
    return device, seed, cond, out


def main(seeds):
    jobs = [(d, s, c) for s in seeds for c in CONDITIONS for d in DEVICE_IDS]
    with Pool(8) as pool:
        res = pool.map(job, jobs, chunksize=1)
    share = lambda rows, key: 100 * sum(r[key][0] for r in rows) / max(sum(r[key][1] for r in rows), 1)
    for cond in CONDITIONS:
        print(f"\n== {cond}  (seeds {' '.join(map(str, seeds))})")
        for name in RULES:
            rows = [o[name] for d, s, c, o in res if c == cond]
            per_dev = [share([o[name] for d, s, c, o in res if c == cond and d == dev], "normal") for dev in DEVICE_IDS]
            if cond.startswith("slow"):
                first = [r["first"] for r in rows if r["first"] is not None]
                print(f"  {name:22} attacker rows alerted {share(rows, 'slow'):5.1f}%  runs with an alert on it {len(first)}/{len(rows)}"
                      f"  median seconds to first {np.median(first) if first else float('nan'):6.0f}")
            else:
                print(f"  {name:22} normal rows alerted {share(rows, 'normal'):5.2f}% (worst device {max(per_dev):5.2f}%)"
                      f"  false alert onsets per device-hour {sum(r['onsets'] for r in rows) / len(rows):6.2f}  random attack rows alerted {share(rows, 'attack'):5.1f}%")


if __name__ == "__main__":
    main([int(x) for x in sys.argv[1:]])
