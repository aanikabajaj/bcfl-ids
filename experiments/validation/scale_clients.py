"""VALIDATION only: is "the defence breaks with 4 attackers of 9" a fixed-cost limit of this defence, or an
artefact of two things nobody had tried adjusting - the trimmed mean's trim count, left at 3 (matching the
3-attacker design point) even when n_attackers is raised to 4, and the dataset's fixed 9 real devices, which
caps how low an attacker's share of the network can go?

Three conditions, same 9 real devices' data throughout, defence=proposed, 3 seeds each:
  baseline      trim=3 (unchanged), n_attackers=4, the 9 real devices - the documented catastrophic result
  trim_fixed    trim=4 (matching n_attackers), same 9 real devices - no new clients, just the one number
  more_clients  trim=4, each real device split into 2 stratified-sampled shards (18 pseudo-clients), the
                same 4 devices compromised but now 4 of 18 (22%) rather than 4 of 9 (44%)

A pseudo-client is a shard of one real device's own traffic, not a tenth device: an "attacker" in
more_clients is a compromised shard of a real device, a narrower claim than "a compromised device" in the
other two conditions. Said plainly in the results, not glossed over.

Usage: python -m experiments.validation.scale_clients
"""
from __future__ import annotations

import json
import time

import numpy as np
import torch

from bcfl_ids.config import DEVICE_IDS, NUM_CLASSES, RUNTIME_DIR, SimConfig
from bcfl_ids.data import load_clients
from bcfl_ids.simulator import ClientData, evaluate_cube, run_simulation
import bcfl_ids.simulator as sim

# New runs go here; the recorded ones are copied into artifacts/results/validation, as for adaptive.py.
OUT_DIR = RUNTIME_DIR / "validation"
OUT_DIR.mkdir(parents=True, exist_ok=True)

ATTACKS = ("fang_trim", "adaptive_gate", "scaler_poison")
SEEDS = (1, 2, 3)
ATTACKER_IDS = (10, 20, 30, 40)  # shard 0 of real devices 1, 2, 3, 4


def shard_clients(clients: list[ClientData], shards: int, seed: int = 0) -> list[ClientData]:
    """Split each client's rows into `shards` pseudo-clients, new id = device * 10 + shard index."""
    out = []
    for c in clients:
        rng = np.random.default_rng(seed + c.device)
        tr_splits = np.array_split(rng.permutation(len(c.y_train)), shards)
        te_splits = np.array_split(rng.permutation(len(c.y_test)), shards)
        for i in range(shards):
            out.append(ClientData(
                c.device * 10 + i,
                np.asarray(c.x_train)[tr_splits[i]], np.asarray(c.y_train)[tr_splits[i]],
                np.asarray(c.x_test)[te_splits[i]], np.asarray(c.y_test)[te_splits[i]],
            ))
    return out


@torch.no_grad()
def evaluate_cube_sharded(model, clients, scale, chunk: int = 200_000) -> np.ndarray:
    """Per-device metrics for sharded clients: a shard (device * 10 + i) counts toward its parent device."""
    cube = np.zeros((len(DEVICE_IDS), NUM_CLASSES, NUM_CLASSES), dtype=np.int64)
    for c in clients:
        i = DEVICE_IDS.index(c.device // 10)
        for s in range(0, len(c.x_test), chunk):
            x = torch.from_numpy(scale.apply(np.asarray(c.x_test[s : s + chunk])))
            pred = model(x).argmax(1).numpy()
            np.add.at(cube[i], (np.asarray(c.y_test[s : s + chunk]).astype(np.int64), pred), 1)
    return cube


def main() -> None:
    torch.set_num_threads(2)
    base_clients = load_clients(frac=0.05, split="test")
    sharded_clients = shard_clients(base_clients, shards=2)
    rows = []
    for condition, clients, trim, attacker_ids in (
        ("trim_fixed", base_clients, 4, None),
        ("more_clients", sharded_clients, 4, ATTACKER_IDS),
    ):
        sim.evaluate_cube = evaluate_cube_sharded if condition == "more_clients" else evaluate_cube
        for attack in ATTACKS:
            for seed in SEEDS:
                t0 = time.perf_counter()
                cfg = SimConfig(attack=attack, n_attackers=4, attacker_ids=attacker_ids, defence="proposed", seed=seed, rounds=20, trim=trim)
                res = run_simulation(clients, cfg, eval_every=20)
                f = res["final"]
                row = {"condition": condition, "attack": attack, "seed": seed, "n_clients": len(clients), "trim": trim,
                       "macro_f1": f["macro_f1"], "attack_recall": f["attack_recall"], "benign_recall": f["benign_recall"],
                       "worst_device_benign_recall": f["worst_device_benign_recall"], "elapsed_s": round(time.perf_counter() - t0, 1)}
                rows.append(row)
                print(condition, attack, seed, round(row["macro_f1"], 3), flush=True)
    payload = {"rows": rows, "attacker_ids_more_clients": list(ATTACKER_IDS),
               "baseline_note": "baseline (trim=3, n_attackers=4, 9 real devices) is the documented catastrophic result already in docs/RESULTS.md and grid.jsonl, not rerun here"}
    (OUT_DIR / "scale_clients.json").write_text(json.dumps(payload, indent=1))
    print("saved", OUT_DIR / "scale_clients.json")


if __name__ == "__main__":
    main()
