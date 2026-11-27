"""The evaluation grid for the autoencoder: every attack against every defence, on the held-out test split.

Same design as experiments/run_grid.py: finished runs are appended to a JSONL file, so an interrupted grid resumes.
Run it only after tune.py and calibrate_gate.py have fixed the settings on validation data.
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
from bcfl_ids.config import ATTACKS, DEFENCES

from .common import RESULTS_AE, compact

_state: dict = {}


def _init(frac: float, threads: int, settings: dict) -> None:
    torch.set_num_threads(threads)
    _state["clients"] = load_ae_clients(frac)
    _state["settings"] = settings


def _run(job: dict) -> dict:
    s = _state["settings"]
    cfg = ae_config(attack=job["attack"], n_attackers=job["n"], defence=job["defence"], seed=job["seed"], rounds=job["rounds"], lr=s["lr"], local_epochs=s["epochs"], cos_min=s["cos_min"], ratio_max=s["ratio_max"])
    return compact(run_ae_simulation(_state["clients"], cfg, DetectParams(q=s["q"], window=s["window"]), eval_split="test"))


def build_jobs(seeds, rounds) -> list[dict]:
    jobs = []
    defences = [d for d in DEFENCES if not DEFENCES[d].fog]     # the autoencoder has no fog gating
    for defence, seed in itertools.product(defences, seeds):
        jobs.append({"attack": "none", "n": 0, "defence": defence, "seed": seed, "rounds": rounds})
    for attack, defence, seed in itertools.product([a for a in ATTACKS if a != "none"], defences, seeds):
        jobs.append({"attack": attack, "n": 3, "defence": defence, "seed": seed, "rounds": rounds})
    for attack, n, defence, seed in itertools.product([a for a in ATTACKS if a != "none"], (1, 2, 4), ("fedavg", "proposed"), seeds):
        jobs.append({"attack": attack, "n": n, "defence": defence, "seed": seed, "rounds": rounds})
    return jobs


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--frac", type=float, default=0.10)
    p.add_argument("--rounds", type=int, default=20)
    p.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--threads", type=int, default=3)
    p.add_argument("--lr", type=float, required=True)
    p.add_argument("--epochs", type=int, required=True)
    p.add_argument("--q", type=float, required=True)
    p.add_argument("--window", type=int, required=True)
    p.add_argument("--cos-min", type=float, required=True)
    p.add_argument("--ratio-max", type=float, required=True)
    p.add_argument("--out", default="grid.jsonl")
    p.add_argument("--limit", type=int, default=0)
    args = p.parse_args()
    settings = {"lr": args.lr, "epochs": args.epochs, "q": args.q, "window": args.window, "cos_min": args.cos_min, "ratio_max": args.ratio_max}

    RESULTS_AE.mkdir(parents=True, exist_ok=True)
    out = RESULTS_AE / args.out
    done = set()
    if out.exists():
        for line in out.read_text().splitlines():
            c = json.loads(line)["config"]
            done.add((c["attack"], c["n_attackers"], c["defence"], c["seed"]))
    jobs = [j for j in build_jobs(args.seeds, args.rounds) if (j["attack"], j["n"], j["defence"], j["seed"]) not in done]
    if args.limit:
        jobs = jobs[: args.limit]
    print(f"{len(done)} done, {len(jobs)} to run; settings {settings}", flush=True)
    (RESULTS_AE / "grid_settings.json").write_text(json.dumps({**settings, "frac": args.frac, "rounds": args.rounds, "seeds": args.seeds}, indent=1))

    start = time.time()
    with mp.get_context("spawn").Pool(args.workers, initializer=_init, initargs=(args.frac, args.threads, settings)) as pool, out.open("a") as f:
        for i, res in enumerate(pool.imap_unordered(_run, jobs), 1):
            f.write(json.dumps({**res, "frac": args.frac}, default=float) + "\n")
            f.flush()
            c, s = res["config"], res["final"]["smoothed"]
            if i % 5 == 0 or i == len(jobs):
                eta = (time.time() - start) / i * (len(jobs) - i) / 60
                print(f"{i}/{len(jobs)} {c['attack']}/{c['n_attackers']}/{c['defence']}/s{c['seed']} det={s['detection_rate']:.3f} fpr={s['false_positive_rate']:.4f} auc={res['final']['auc']} eta={eta:.0f}min", flush=True)


if __name__ == "__main__":
    main()
