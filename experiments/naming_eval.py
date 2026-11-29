"""The binned detector with the proposed defence against every attack, on the held-out test split.

Same sample, rounds, seeds and thread count as the grid, so the numbers sit beside its "proposed" column.
The number of bins was chosen on the validation split. Finished runs are kept, so this resumes.
"""
from __future__ import annotations

import json
import multiprocessing as mp

import torch

from bcfl_ids.config import ATTACKS, RESULTS_DIR, SimConfig
from bcfl_ids.data import load_clients
from bcfl_ids.simulator import run_simulation

from .common import compact

BINS = 8  # fewer false alarms than 16 on validation, nearly the same gain
OUT = RESULTS_DIR / f"naming_eval_bins{BINS}.jsonl"
_clients = None


def _init() -> None:
    global _clients
    torch.set_num_threads(2)
    _clients = load_clients(frac=0.05, split="test")


def _run(job: tuple) -> dict:
    attack, seed = job
    cfg = SimConfig(attack=attack, n_attackers=0 if attack == "none" else 3, defence="proposed", seed=seed, bins=BINS)
    return compact(run_simulation(_clients, cfg, eval_every=cfg.rounds))


def main() -> None:
    done = set()
    if OUT.exists():
        for line in OUT.read_text().splitlines():
            c = json.loads(line)["config"]
            done.add((c["attack"], c["seed"]))
    jobs = [(a, s) for s in (1, 2, 3) for a in ATTACKS if (a, s) not in done]
    print(f"{len(done)} done, {len(jobs)} to run", flush=True)
    with mp.get_context("spawn").Pool(3, initializer=_init) as pool, OUT.open("a") as f:
        for i, r in enumerate(pool.imap_unordered(_run, jobs), 1):
            f.write(json.dumps(r) + "\n")
            f.flush()
            c = r["config"]
            print(f"{i}/{len(jobs)} {c['attack']}/s{c['seed']} f1={r['final']['macro_f1']:.3f} merged={r['final']['macro_f1_merged']:.3f}", flush=True)


if __name__ == "__main__":
    main()
