"""Is the vote's 20-rows-in-2-s minimum why the spread attacker never alerts? Original model, no drift, devices 2 and 3."""
from pathlib import Path

import numpy as np

from bcfl_ids.data import signed_log
from live.extractor import FeatureExtractor
from live.scoring import ModelBundle, Scorer, TimedVote
from live.sources import STEADY, EndlessSource

b = ModelBundle.load(Path("artifacts/ae_lab"))
scorer = Scorer(b)
for d in (2, 3):
    for steady in (30.0, 0.0):
        out = {}
        for seed in (101, 102, 103):
            pkts, y = EndlessSource(d, seed, attack_prob=0.0, steady=steady, steady_from=600.0).pop(4200.0)
            t = np.array([p.t for p in pkts])
            flags = scorer.errors(signed_log(FeatureExtractor().process(pkts)).astype(np.float32)) > b.threshold
            rows_in_2s = np.arange(len(t)) - np.searchsorted(t, t - 2.0, side="right") + 1
            late = t >= 600.0
            for min_rows in (20, 10, 5):
                alert = TimedVote(b.window, 2.0, min_rows).push_many(t, flags)
                for name, m in (("attacker", late & (y == STEADY)), ("other", late & (y == 0))):
                    if m.any():
                        out.setdefault((min_rows, name), []).append(100 * alert[m].mean())
            if steady:
                out.setdefault("rows", []).append(float(np.median(rows_in_2s[late & (y == STEADY)])))
        label = "with attacker" if steady else "no attacker  "
        extra = f"  median rows in the 2 s window at attacker rows: {np.mean(out.pop('rows')):.0f}" if steady else ""
        print(f"dev{d} {label}" + "".join(f" | min_rows {k[0]} {k[1]} alerted {np.mean(v):.1f}%" for k, v in out.items()) + extra)
