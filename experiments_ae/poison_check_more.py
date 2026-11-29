"""The own-device trusted check (o100) where the first study did not look. Test split, 3 of 9 attackers, seeds 1-3.

1. The attacks it was not run against: random_weights, sign_flip, lie, minmax, fang_trim, scaler_poison.
2. "mixed": an attacker who knows the check. It trains on its own normal rows and an equal number of attack rows, so its
   update still lowers the error on normal traffic while teaching the model the attacks. Run with and without the check.

Results go to artifacts/results_ae/poison_check_more.jsonl (resumable). Run: python -m experiments_ae.poison_check_more
"""
from __future__ import annotations

import json
import multiprocessing as mp

import numpy as np
import torch

import bcfl_ae.federated as fed
from bcfl_ae.data import load_ae_clients
from bcfl_ae.detect import DetectParams

from .common import RESULTS_AE, compact

OUT = RESULTS_AE / "poison_check_more.jsonl"
CHECK = {"per_device": 100, "max_ratio": 1.00, "own": True}
OTHERS = ("random_weights", "sign_flip", "lie", "minmax", "fang_trim", "scaler_poison")
_state: dict = {}


def _init() -> None:
    torch.set_num_threads(2)
    _state["s"] = json.loads((RESULTS_AE / "grid_settings.json").read_text())
    _state["clients"] = load_ae_clients(_state["s"]["frac"])


def _mixed(c, attack, scale):
    """Normal and attack rows in equal number."""
    bad = np.tile(c.x_attack, (max(1, int(np.ceil(len(c.x_train) / len(c.x_attack)))), 1))[: len(c.x_train)]
    return torch.from_numpy(scale.apply(np.concatenate([c.x_train, bad])))


def _run(job: tuple) -> dict:
    kind, variant, seed = job
    s = _state["s"]
    original = fed.poisoned_training_set
    if kind == "mixed":
        fed.poisoned_training_set = _mixed
    try:
        cfg = fed.ae_config(attack="label_flip" if kind == "mixed" else kind, n_attackers=3, defence="proposed", seed=seed, rounds=s["rounds"], lr=s["lr"],
                            local_epochs=s["epochs"], cos_min=s["cos_min"], ratio_max=s["ratio_max"])
        trusted = {**CHECK, "seed": seed} if variant == "o100" else None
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
    jobs = [(a, "o100", s) for s in (1, 2, 3) for a in OTHERS] + [("mixed", v, s) for s in (1, 2, 3) for v in ("none", "o100")]
    jobs = [j for j in jobs if j not in done]
    print(f"{len(done)} done, {len(jobs)} to run", flush=True)
    with mp.get_context("spawn").Pool(3, initializer=_init) as pool, OUT.open("a") as f:
        for i, r in enumerate(pool.imap_unordered(_run, jobs), 1):
            f.write(json.dumps(r, default=float) + "\n")
            f.flush()
            m = r["final"]["smoothed"]
            print(f"{i}/{len(jobs)} {r['kind']}/{r['variant']}/s{r['config']['seed']} det={m['detection_rate']:.3f} excl_frozen={m['detection_rate_excl_frozen']:.3f} fpr={m['false_positive_rate']:.4f}", flush=True)


if __name__ == "__main__":
    main()
