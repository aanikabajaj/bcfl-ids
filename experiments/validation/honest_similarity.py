"""How alike are two HONEST devices' updates, in one round and summed over rounds? Validation, no attacker."""
import sys

import torch

import bcfl_ids.simulator as sim
from bcfl_ids.config import SimConfig
from bcfl_ids.data import load_clients

torch.set_num_threads(4)
clients = load_clients(frac=0.05, split="val", test_frac=0.05)
gate = sim.gate_round
for seed in (101, 102, 103):
    history, rows = [], []

    def gate_round(stack, devices, *a):
        dev = stack - stack.median(0).values
        history.append(dev)
        total = torch.stack(history).sum(0)
        for name, m in (("raw", stack), ("deviation", dev), ("summed", total)):
            u = m / m.norm(dim=1, keepdim=True).clamp_min(1e-12)
            c = u @ u.T
            c.fill_diagonal_(-1)
            rows.append((name, len(history), float(c.max())))
        return gate(stack, devices, *a)

    sim.gate_round = gate_round
    sim.run_simulation(clients, SimConfig(seed=seed), eval_every=1000)
    for name in ("raw", "deviation", "summed"):
        v = [x for n, r, x in rows if n == name]
        print(f"seed {seed} {name:9} highest honest pair similarity: any round {max(v):.3f}; from round 5 on {max(x for n, r, x in rows if n == name and r >= 5):.3f}", flush=True)
