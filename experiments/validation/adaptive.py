"""Defences against the adaptive attacker, VALIDATION only; the attacker knows each one. Usage: python -m experiments.validation.adaptive <variant> <attack> <seed>

voteX: every device loads global+update and measures its class-balanced loss on a few of its own training rows, relative to
the current global model. An update is rejected if the median of those ratios is above X. Attackers lie in their votes.
"""
import json
import sys

import torch
from torch import nn

import bcfl_ids.attacks as atk
import bcfl_ids.simulator as sim
from bcfl_ids.config import DEFENCES, Defence, SimConfig
from bcfl_ids.data import load_clients
from bcfl_ids.defences import GateVerdict, score_updates
from bcfl_ids.model import Detector, load_flat

from bcfl_ids.config import RUNTIME_DIR

OUT_DIR = RUNTIME_DIR / "validation"  # new runs go here; the recorded ones are in artifacts/results/validation
OUT_DIR.mkdir(parents=True, exist_ok=True)

variant, attack, seed = sys.argv[1], sys.argv[2], int(sys.argv[3])
torch.set_num_threads(2)
kw = dict(seed=seed, attack=attack, n_attackers=0 if attack == "none" else 3, defence="proposed")
clients = load_clients(frac=0.05, split="val")
attackers = sim.choose_attackers(SimConfig(**kw))

if variant.startswith("cos"):
    kw["cos_min"] = float(variant[3:])
if variant == "median":
    DEFENCES["gm"] = Defence("gm", agg="median", gate=True, reputation=True, robust_scaler=True)
    kw["defence"] = "gm"

if variant.startswith("vote"):
    limit = float(variant[4:])
    state, sets, probe = {}, {}, Detector()

    train = sim.local_train

    def local_train(m, w, x, y, cfg, gen):
        state["w"] = w
        for c in clients:  # remember which rows belong to which device, in scaled form
            if len(y) == len(c.y_train) and c.device not in sets and torch.equal(y, torch.from_numpy(c.y_train.astype("int64"))):
                g = torch.Generator().manual_seed(c.device)
                idx = torch.cat([i[torch.randperm(len(i), generator=g)[:200]] for i in (torch.nonzero(y == k).flatten() for k in y.unique())])
                sets[c.device] = (x[idx], y[idx])
        return train(m, w, x, y, cfg, gen)

    sim.local_train = local_train

    @torch.no_grad()
    def loss(w, device):
        load_flat(probe, w.clone())
        x, y = sets[device]
        each = nn.functional.cross_entropy(probe(x), y, reduction="none")
        return float(torch.stack([each[y == k].mean() for k in y.unique()]).mean())

    def vote_ratio(update, base):
        return float(torch.tensor([loss(state["w"] + update, d) / max(base[d], 0.05) for d in sets]).median())

    def votes(stack, devices):
        base = {d: loss(state["w"], d) for d in sets}
        out = []
        for u, owner in zip(stack, devices):
            r = []
            for d in sets:
                if d in attackers:  # worst case: attackers praise each other and condemn the honest
                    r.append(0.0 if owner in attackers else 100.0)
                else:
                    r.append(loss(state["w"] + u, d) / max(base[d], 0.05))
            r = sorted(r)
            out.append(r[len(r) // 2])
        return out

    gate = sim.gate_round

    def gate_round(stack, devices, defence, cos_min, ratio_max, *rest):
        verdicts = gate(stack, devices, defence, cos_min, ratio_max, *rest)
        med = votes(stack, devices)
        return [v if r <= limit else GateVerdict(v.cosine, v.norm_ratio, False, min(v.score, 40), f"devices' own data says harmful ({r:.2f})") for v, r in zip(verdicts, med)]

    sim.gate_round = gate_round

    def craft(name, honest, m, n, poison, cos_min, ratio_max, gen, original=atk.craft_update):
        if name != "adaptive_gate":
            return original(name, honest, m, n, poison, cos_min, ratio_max, gen)
        mean = honest.mean(0)
        direction = poison / poison.norm().clamp_min(1e-12)
        base = {d: loss(state["w"], d) for d in sets if d not in attackers}
        best = mean
        for a in [i / 20 for i in range(1, 21)]:  # the strongest mix that passes BOTH checks
            cand = (1 - a) * mean + a * 2.0 * mean.norm() * direction
            trial = torch.cat([honest, cand.unsqueeze(0).repeat(m, 1)])
            if not score_updates(trial, cos_min, ratio_max)[-1].passed:
                continue
            r = sorted([loss(state["w"] + cand, d) / max(base[d], 0.05) for d in base] + [0.0] * m)
            if r[len(r) // 2] <= limit:
                best = cand
        return best

    atk.craft_update = craft

r = sim.run_simulation(clients, SimConfig(**kw), eval_every=1000)
f = r["final"]
row = {"variant": variant, "attack": attack, "seed": seed, **{k: f[k] for k in ("macro_f1", "attack_recall", "benign_recall", "worst_device_benign_recall")},
       "honest_rej": r["false_reject_rate"], "att_rej": r["attacker_reject_rate"] or 0.0, "minutes": r["elapsed_s"] / 60}
with open((OUT_DIR / "adaptive.jsonl"), "a") as out:
    out.write(json.dumps(row) + "\n")
print(variant, attack, seed, round(row["macro_f1"], 3), flush=True)
