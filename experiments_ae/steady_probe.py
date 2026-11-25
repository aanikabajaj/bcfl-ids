"""Why are the evenly spread attacker's rows not alerted after the re-baseline? Re-run the R_LST_none setting up to the re-baseline
(devices 2 and 3 only: a local re-baseline is per device), keep the old and new model, and score the same traffic with both."""
import contextlib
import io
import sys

import numpy as np

from live import lab, lab_run
from live.extractor import FeatureExtractor
from live.scoring import make_vote
from bcfl_ids.data import signed_log
from live.sources import STEADY, EndlessSource

seed = int(sys.argv[1])
case = sys.argv[2] if len(sys.argv) > 2 else "none"   # none: attacker rows trained on; plain: removed by the check; absent: no attacker before the re-baseline
got = {}
orig = lab_run.Run._rebaseline


def capture(self, mode):
    got["old"] = {d: (a.scorer.model, a.scorer.scale, a.scorer.threshold) for d, a in self.agents.items()}
    info = orig(self, mode)
    got["new"] = {d: (a.scorer.model, a.scorer.scale, a.scorer.threshold) for d, a in self.agents.items()}
    got["bundle"] = self.bundle
    return info


lab_run.Run._rebaseline = capture
sys.argv = ["x", "--endless", "--speed", "2000", "--hours", "1.76", "--seed", str(seed), "--model", "artifacts/ae_lab", "--devices", "2", "3",
            "--drift-at", "3600", "--drift-kind", "new_service", "--drift-strength", "10", "--profile", "drift-repair",
            "--operator-confirm-after", "1800", "--rebaseline-novel-persist", "0.2" if case == "plain" else "0", "--rebaseline-novel-burst", "0",
            "--steady", "0" if case == "absent" else "30", "--steady-devices", "2", "3"]
with contextlib.redirect_stdout(io.StringIO()):
    lab_run.main()


def errors(model_scale_thr, x):
    import torch
    model, scale, _ = model_scale_thr
    xb = torch.from_numpy(scale.apply(x))
    with torch.no_grad():
        return ((model(xb) - xb) ** 2).mean(1).numpy()


for d in (2, 3):
    old, new = got["old"][d], got["new"][d]
    print(f"[{case}] seed {seed} device {d}: threshold old {old[2]:.3f} -> new {new[2]:.3f}")
    for drift in ("", "new_service"):
        # one hour of traffic with the attacker (no random attacks), from stream second 0; the first 10 min only warm up the extractor
        src = EndlessSource(d, seed + 100, attack_prob=0.0, drift_at=(1.0 if drift else None), drift_kind=drift, drift_strength=10.0, steady=30.0, steady_from=600.0)
        pkts, y = src.pop(4200.0)
        x = signed_log(FeatureExtractor().process(pkts)).astype(np.float32)
        t = np.array([p.t for p in pkts])
        service = np.array([lab.cloud_ip(d, 3) in (p.src_ip, p.dst_ip) and 8443 in (p.sport, p.dport) for p in pkts])
        groups = {"attacker": y == STEADY, "new service": service & (y == 0), "usual traffic": ~service & (y == 0)}
        eo, en = errors(old, x), errors(new, x)
        print(f"  traffic {'with the new service' if drift else 'without drift'}")
        for label, flags in (("old model, old thr", eo > old[2]), ("new model, new thr", en > new[2]), ("new model, old thr", en > old[2]), ("old model, new thr", eo > new[2])):
            alert = make_vote(got["bundle"]).push_many(t, flags)
            cells = []
            for g, m in groups.items():
                m = m & (t >= 600.0)
                if m.any():
                    cells.append(f"{g} flagged {100 * flags[m].mean():5.1f}% alerted {100 * alert[m].mean():5.1f}%")
            print(f"    {label:19} " + " | ".join(cells))
        for g, m in groups.items():
            m = m & (t >= 600.0)
            if m.any():
                print(f"    median error/threshold, {g:13}: old {np.median(eo[m]) / old[2]:.3f}  new {np.median(en[m]) / new[2]:.3f}   rows {int(m.sum())}")
