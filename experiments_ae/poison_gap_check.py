"""The own-device check plus a known-attack gap rule, against the mixed attacker and others. Test split, 3 of 9, seeds 1-3.

Rule (chosen from poison_attack_rows_probe.py, which does not use the test split): also reject an update if the error ratio
on known attack rows is below the error ratio on the device's own normal rows. mixed50 / mixed20: half, or a fifth, of
the attacker's training rows are attacks. Results: artifacts/results_ae/poison_gap_check.jsonl (resumable).
Run: python -m experiments_ae.poison_gap_check
"""
from __future__ import annotations

import json
import multiprocessing as mp

import numpy as np
import torch

from bcfl_ae.detect import DetectParams

from .common import RESULTS_AE, compact
from .poison_check_more import CHECK, _init, _state, fed

OUT = RESULTS_AE / "poison_gap_check.jsonl"
GAP = {**CHECK, "use_attack": True, "attack_per_device": 30, "min_gap": 1.0}
SHARE = {"mixed50": 0.5, "mixed20": 0.2}


def _mixer(share: float):
    def poisoned(c, attack, scale):
        n_bad = int(round(len(c.x_train) * share / (1 - share)))
        bad = np.tile(c.x_attack, (max(1, int(np.ceil(n_bad / len(c.x_attack)))), 1))[:n_bad]
        return torch.from_numpy(scale.apply(np.concatenate([c.x_train, bad])))

    return poisoned


def _run(job: tuple) -> dict:
    kind, variant, seed = job
    s = _state["s"]
    original = fed.poisoned_training_set
    if kind in SHARE:
        fed.poisoned_training_set = _mixer(SHARE[kind])
    try:
        cfg = fed.ae_config(attack="label_flip" if kind in SHARE else kind, n_attackers=0 if kind == "none" else 3, defence="proposed", seed=seed,
                            rounds=s["rounds"], lr=s["lr"], local_epochs=s["epochs"], cos_min=s["cos_min"], ratio_max=s["ratio_max"])
        trusted = {"gap": {**GAP, "seed": seed}, "none": None}[variant]
        res = compact(fed.run_ae_simulation(_state["clients"], cfg, DetectParams(q=s["q"], window=s["window"]), eval_split="test", trusted_cfg=trusted))
    finally:
        fed.poisoned_training_set = original
    return {**res, "kind": kind, "variant": variant}


def main() -> None:
    done = set()
    if OUT.exists():
        for line in OUT.read_text().splitlines():
            r = json.loads(line)
            done.add((r["kind"], r["variant"], r["config"]["seed"]))
    kinds = ("none", "mixed50", "mixed20", "label_flip", "adaptive_gate", "fang_trim", "lie")
    jobs = [(k, "gap", s) for s in (1, 2, 3) for k in kinds] + [("mixed20", "none", s) for s in (1, 2, 3)]
    jobs = [j for j in jobs if j not in done]
    print(f"{len(done)} done, {len(jobs)} to run", flush=True)
    with mp.get_context("spawn").Pool(3, initializer=_init) as pool, OUT.open("a") as f:
        for i, r in enumerate(pool.imap_unordered(_run, jobs), 1):
            f.write(json.dumps(r, default=float) + "\n")
            f.flush()
            m = r["final"]["smoothed"]
            print(f"{i}/{len(jobs)} {r['kind']}/{r['variant']}/s{r['config']['seed']} excl_frozen={m['detection_rate_excl_frozen']:.3f} fpr={m['false_positive_rate']:.4f}", flush=True)


if __name__ == "__main__":
    main()
