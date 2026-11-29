"""Can known attack rows tell the mixed attacker from honest clients? No evaluation, nothing is rejected by the check.

For every update: how the mean error changes on the device's own trusted normal rows, and on known attack rows, mean and
median over rows. Writes runtime/validation/attack_rows_probe.json. Run: python -m experiments_ae.poison_attack_rows_probe
"""
from __future__ import annotations

import json
import multiprocessing as mp

import numpy as np
import torch

import bcfl_ids.config as C
from bcfl_ae.data import load_ae_clients
from bcfl_ae.detect import DetectParams
from bcfl_ae.model import row_errors
from bcfl_ae.trusted import TrustedCheck
from bcfl_ids.model import load_flat

from .poison_check_more import _init, _mixed, _state, fed

OUT = C.RUNTIME_DIR / "validation" / "attack_rows_probe.json"


def _run(job: tuple) -> list[dict]:
    attacked, seed = job
    s = _state["s"]
    log: list[dict] = []
    original_set, original = fed.poisoned_training_set, TrustedCheck.verdicts

    def verdicts(self, model, w, updates, devices=None):
        def errors(v, x):
            load_flat(model, v.clone())
            return row_errors(model, x.numpy())

        rnd = len(log) // 9 + 1
        base_att = errors(w, self.attack_rows)
        for i, u in enumerate(updates):
            own = self.own_rows[devices[i]]
            a, b, c = errors(w + u, self.attack_rows), errors(w, own), errors(w + u, own)
            log.append({"seed": seed, "attacked": attacked, "round": rnd, "device": devices[i],
                        "own": float(c.mean() / b.mean()), "att": float(a.mean() / base_att.mean()), "att_median": float(np.median(a / np.maximum(base_att, 1e-12)))})
        load_flat(model, w.clone())
        return [{"ratio": 1.0, "attack_ratio": None, "ok": True} for _ in devices]

    TrustedCheck.verdicts = verdicts
    fed.poisoned_training_set = _mixed
    try:
        cfg = fed.ae_config(attack="label_flip" if attacked else "none", n_attackers=3 if attacked else 0, defence="proposed", seed=seed, rounds=s["rounds"],
                            lr=s["lr"], local_epochs=s["epochs"], cos_min=s["cos_min"], ratio_max=s["ratio_max"])
        r = fed.run_ae_simulation(_state["clients"], cfg, DetectParams(q=s["q"], window=s["window"]), eval_split=None,
                                  trusted_cfg={"per_device": 100, "max_ratio": 1.0, "own": True, "use_attack": True, "attack_per_device": 30, "seed": seed})
    finally:
        TrustedCheck.verdicts, fed.poisoned_training_set = original, original_set
    for row in log:
        row["malicious"] = row["device"] in r["config"]["attacker_ids"]
    return log


def main() -> None:
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with mp.get_context("spawn").Pool(3, initializer=_init) as pool:
        rows = [row for log in pool.map(_run, [(a, s) for s in (1, 2, 3) for a in (False, True)]) for row in log]
    OUT.write_text(json.dumps(rows))
    groups = {"honest, no attack": [r for r in rows if not r["attacked"]], "honest, under attack": [r for r in rows if r["attacked"] and not r["malicious"]],
              "mixed attacker": [r for r in rows if r["malicious"]]}
    for key in ("own", "att", "att_median", "gap", "gap_median"):
        for name, g in groups.items():
            v = np.array([r["att"] / r["own"] if key == "gap" else r["att_median"] / r["own"] if key == "gap_median" else r[key] for r in g])
            print(f"{key:11} {name:22} n={len(v):4} 5%={np.quantile(v, .05):.3f} median={np.median(v):.3f} 95%={np.quantile(v, .95):.3f}", flush=True)


if __name__ == "__main__":
    main()
