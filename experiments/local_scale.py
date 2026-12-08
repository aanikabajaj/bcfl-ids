"""Shared feature scale against each device using only its own statistics. Plain averaging, no attacker, test data.

    python -m experiments.local_scale
"""
from __future__ import annotations

import dataclasses

import numpy as np
import torch

from bcfl_ids.config import SimConfig
from bcfl_ids.data import load_clients
from bcfl_ids.scaler import aggregate_pooled, client_stats
from bcfl_ids.simulator import run_simulation

from .common import save_json


def own_scaled(client, chunk: int = 200_000):
    """The client's rows standardised with its own mean and deviation. The simulator's shared scale then changes almost nothing."""
    scale = aggregate_pooled([client_stats(client.x_train)])
    test = np.concatenate([scale.apply(np.asarray(client.x_test[i : i + chunk])) for i in range(0, len(client.x_test), chunk)])
    return dataclasses.replace(client, x_train=scale.apply(np.asarray(client.x_train)), x_test=test)


def main() -> None:
    torch.set_num_threads(2)
    shared = load_clients(frac=0.05, split="test")
    own = [own_scaled(c) for c in shared]
    runs = []
    for seed in (1, 2, 3):
        for name, clients in (("shared", shared), ("own", own)):
            final = run_simulation(clients, SimConfig(defence="fedavg", rounds=20, seed=seed), eval_every=20)["final"]
            devices = {d: v["benign_recall"] for d, v in final["devices"].items()}
            runs.append({"seed": seed, "scale": name, "benign_recall": final["benign_recall"], "attack_recall": final["attack_recall"], "macro_f1": final["macro_f1"], "device_benign_recall": devices})
            print(seed, name, "benign %.4f, worst device %.4f, macro F1 %.3f" % (final["benign_recall"], min(devices.values()), final["macro_f1"]), flush=True)
    save_json("local_scale.json", runs)


if __name__ == "__main__":
    main()
