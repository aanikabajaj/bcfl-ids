"""Collusion check, VALIDATION only. Usage: python -m experiments.validation.copy_check <base|clone> <none|same|fresh|fixed> <seed>

clone: reject any update that is more than 0.9 alike (cosine) to another's, either in this round or in the sum so far of
each device's departures from the median update.
same:  the adaptive attackers send identical updates (as in the grid).
fresh: each attacker adds its own random difference, new every round (about 0.86 alike).
fixed: each attacker adds its own random difference, the same every round.
"""
import json
import sys

import torch

import bcfl_ids.simulator as sim
from bcfl_ids.config import SimConfig
from bcfl_ids.data import load_clients
from bcfl_ids.defences import GateVerdict

from bcfl_ids.config import RUNTIME_DIR

OUT_DIR = RUNTIME_DIR / "validation"  # new runs go here; the recorded ones are in artifacts/results/validation
OUT_DIR.mkdir(parents=True, exist_ok=True)

variant, mode, seed = sys.argv[1], sys.argv[2], int(sys.argv[3])
torch.set_num_threads(2)
LIMIT, NOISE = 0.9, 0.4
kw = dict(seed=seed, attack="none" if mode == "none" else "adaptive_gate", n_attackers=0 if mode == "none" else 3, defence="proposed")
clients = load_clients(frac=0.05, split="val")
attackers = sim.choose_attackers(SimConfig(**kw))
gate, summed, rounds = sim.gate_round, {}, [0]


def alike(rows):
    u = rows / rows.norm(dim=1, keepdim=True).clamp_min(1e-12)
    c = u @ u.T
    c.fill_diagonal_(-1)
    return c.max(1).values


def gate_round(stack, devices, defence, cos_min, ratio_max, *rest):
    rounds[0] += 1
    if mode in ("fresh", "fixed"):  # in place: this same stack is what gets aggregated
        for i, d in enumerate(devices):
            if d in attackers:
                g = torch.Generator().manual_seed(seed * 100 + d + (1000 * rounds[0] if mode == "fresh" else 0))
                n = torch.randn(stack.shape[1], generator=g)
                stack[i] = stack[i] + NOISE * stack[i].norm() * n / n.norm()
    verdicts = gate(stack, devices, defence, cos_min, ratio_max, *rest)
    if variant != "clone":
        return verdicts
    departure = stack - stack.median(0).values
    for i, d in enumerate(devices):
        summed[d] = summed.get(d, 0) + departure[i]
    now, over_time = alike(stack), alike(torch.stack([summed[d] for d in devices]))
    return [v if max(a, b) <= LIMIT else GateVerdict(v.cosine, v.norm_ratio, False, min(v.score, 40), "nearly a copy of another device's updates")
            for v, a, b in zip(verdicts, now.tolist(), over_time.tolist())]


sim.gate_round = gate_round
r = sim.run_simulation(clients, SimConfig(**kw), eval_every=1000)
f = r["final"]
row = {"variant": variant, "mode": mode, "seed": seed, **{k: f[k] for k in ("macro_f1", "attack_recall", "benign_recall", "worst_device_benign_recall")},
       "honest_rej": r["false_reject_rate"], "att_rej": r["attacker_reject_rate"] or 0.0}
with open((OUT_DIR / "copy_check.jsonl"), "a") as out:
    out.write(json.dumps(row) + "\n")
print(variant, mode, seed, round(row["macro_f1"], 3), flush=True)
