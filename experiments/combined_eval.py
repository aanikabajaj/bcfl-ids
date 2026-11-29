"""The two optional classifier changes together: 8 bins and the copy check, against every attack, on the test split.

Same settings as the runs of each alone (naming_eval, copycheck_eval). Writes artifacts/results/combined_eval.jsonl
(resumable). Run `python -m experiments.combined_eval`.
"""
from __future__ import annotations

import json
import multiprocessing as mp

import torch

from bcfl_ids.config import ATTACKS, RESULTS_DIR

from . import copycheck_eval as copy_check

BINS = 8
OUT = RESULTS_DIR / "combined_eval.jsonl"


def _run(job: tuple) -> dict:
    return copy_check.run_one(copy_check._clients, *job, bins=BINS)


def main() -> None:
    torch.set_num_threads(2)
    done = set()
    if OUT.exists():
        for line in OUT.read_text().splitlines():
            r = json.loads(line)
            done.add((r["label"], r["config"]["seed"]))
    jobs = [(a, s) for s in (1, 2, 3) for a in (*ATTACKS, "adaptive_disguised") if (a, s) not in done]
    print(f"{len(done)} done, {len(jobs)} to run", flush=True)
    with mp.get_context("spawn").Pool(3, initializer=copy_check._init) as pool, OUT.open("a") as f:
        for i, r in enumerate(pool.imap_unordered(_run, jobs), 1):
            f.write(json.dumps(r) + "\n")
            f.flush()
            print(f"{i}/{len(jobs)} {r['label']}/s{r['config']['seed']} f1={r['final']['macro_f1']:.3f}", flush=True)


if __name__ == "__main__":
    main()
