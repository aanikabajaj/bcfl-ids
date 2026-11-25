"""Data poisoning of the dataset autoencoder, with and without the coordinator's trusted-data check (bcfl_ae/trusted.py).

Attacks: label_flip, targeted_evasion, scaling (attackers train on attack traffic as if it were normal) and adaptive_gate. Attackers 1-4 of 9, seeds 1-3,
the grid's settings (artifacts/results_ae/grid_settings.json), the 'proposed' defence stack plus one of:
  t125   trusted normal rows, reject if the error on them rises by more than 25%
  t110   same, 10%
  t110a  t110 plus known attack rows: reject if the error on them falls by more than 10%
  o100/o110  each update tested on its own device's trusted rows (ratio limit 1.00 / 1.10)
Results are appended to artifacts/results_ae/poison_data.jsonl (resumable). Baselines (fedavg, proposed without the check) are in grid.jsonl.
Run: python -m experiments_ae.poison_data_defence [--workers 4]
"""
from __future__ import annotations

import argparse
import itertools
import json
import multiprocessing as mp
import time

import torch

from bcfl_ae.data import load_ae_clients
from bcfl_ae.detect import DetectParams
from bcfl_ae.federated import ae_config, run_ae_simulation

from .common import RESULTS_AE, compact

VARIANTS = {
    "t125": {"per_device": 100, "max_ratio": 1.25},
    "t110": {"per_device": 100, "max_ratio": 1.10},
    "t110a": {"per_device": 100, "max_ratio": 1.10, "use_attack": True, "attack_per_device": 30, "attack_drop": 0.10},
    # each client's update is tested on its own device's trusted rows (an honest update lowers that error; a poisoned one raises it)
    "o100": {"per_device": 100, "max_ratio": 1.00, "own": True},
    "o110": {"per_device": 100, "max_ratio": 1.10, "own": True},
}
ATTACKS = ("label_flip", "targeted_evasion", "scaling", "adaptive_gate")
_state: dict = {}


def _init(threads: int) -> None:
    torch.set_num_threads(threads)
    s = json.loads((RESULTS_AE / "grid_settings.json").read_text())
    _state["s"] = s
    _state["clients"] = load_ae_clients(s["frac"])


def _run(job: dict) -> dict:
    s = _state["s"]
    cfg = ae_config(attack=job["attack"], n_attackers=job["n"], defence="proposed", seed=job["seed"], rounds=s["rounds"], lr=s["lr"], local_epochs=s["epochs"], cos_min=s["cos_min"], ratio_max=s["ratio_max"])
    res = compact(run_ae_simulation(_state["clients"], cfg, DetectParams(q=s["q"], window=s["window"]), eval_split="test", trusted_cfg={**VARIANTS[job["variant"]], "seed": job["seed"]}))
    return {**res, "variant": job["variant"]}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
    p.add_argument("--out", default="poison_data.jsonl")
    a = p.parse_args()
    out = RESULTS_AE / a.out
    done = set()
    if out.exists():
        for line in out.read_text().splitlines():
            r = json.loads(line); c = r["config"]
            done.add((r["variant"], c["attack"], c["n_attackers"], c["seed"]))
    jobs = [{"variant": v, "attack": at, "n": n, "seed": sd} for v, at, n, sd in itertools.product(VARIANTS, ("none",) + ATTACKS, (0, 1, 2, 3, 4), a.seeds)
            if (at == "none") == (n == 0) and (v, at, n, sd) not in done]
    print(f"{len(done)} done, {len(jobs)} to run", flush=True)
    t0 = time.time()
    with mp.get_context("spawn").Pool(a.workers, initializer=_init, initargs=(a.threads,)) as pool, out.open("a") as f:
        for i, res in enumerate(pool.imap_unordered(_run, jobs), 1):
            f.write(json.dumps(res, default=float) + "\n"); f.flush()
            c, s = res["config"], res["final"]["smoothed"]
            if i % 5 == 0 or i == len(jobs):
                print(f"{i}/{len(jobs)} {res['variant']}/{c['attack']}/{c['n_attackers']}/s{c['seed']} det={s['detection_rate']:.3f} fpr={s['false_positive_rate']:.4f} eta={(time.time() - t0) / i * (len(jobs) - i) / 60:.0f}min", flush=True)


if __name__ == "__main__":
    main()
