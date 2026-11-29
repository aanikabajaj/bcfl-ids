"""One federated variant, no attacker, scored on the VALIDATION part only. Usage: python -m experiments.validation.variants <variant> <seed>"""
import json
import sys
from dataclasses import replace

import numpy as np
import torch
from torch import nn

import bcfl_ids.model as model_mod
import bcfl_ids.simulator as sim
from bcfl_ids.config import NUM_CLASSES, NUM_FEATURES, PROCESSED_DIR, SimConfig
from bcfl_ids.data import load_clients

from bcfl_ids.config import RUNTIME_DIR

OUT_DIR = RUNTIME_DIR / "validation"  # new runs go here; the recorded ones are in artifacts/results/validation
OUT_DIR.mkdir(parents=True, exist_ok=True)

variant, seed = sys.argv[1], int(sys.argv[2])
torch.set_num_threads(2)
kw = dict(rounds=20, seed=seed, defence="proposed")
frac = 0.05
parts = variant.split("+")


def net(widths):
    class Net(nn.Module):
        def __init__(self, _edges=None):
            super().__init__()
            layers, last = [], NUM_FEATURES
            for w in widths:
                layers += [nn.Linear(last, w), nn.ReLU()]
                last = w
            self.net = nn.Sequential(*layers, nn.Linear(last, NUM_CLASSES))

        def forward(self, x):
            return self.net(x)

    return Net


for p in parts:
    if p == "rounds60":
        kw["rounds"] = 60
    elif p == "epochs3":
        kw["local_epochs"] = 3
    elif p == "wide":
        sim.Detector = model_mod.Detector = net((256, 128, 64))
    elif p in ("sqrtw", "now"):
        original = sim.class_weights
        sim.class_weights = (lambda y: original(y).sqrt()) if p == "sqrtw" else (lambda y: (original(y) > 0).float())
    elif p == "data15":
        frac = 0.15
    elif p == "decay":  # learning rate falls tenfold over the run
        train, calls = sim.local_train, [0]

        def local_train(m, w, x, y, cfg, gen, train=train, calls=calls):
            r = calls[0] // 9
            calls[0] += 1
            return train(m, w, x, y, replace(cfg, lr=cfg.lr * 0.1 ** (r / max(1, cfg.rounds - 1))), gen)

        sim.local_train = local_train

clients = load_clients(frac=frac, split="val")
if "nojit" in parts:  # the mean-jitter columns hold a clock value
    names = json.loads((PROCESSED_DIR / "features.json").read_text())
    drop = [i for i, n in enumerate(names) if n.startswith("HH_jit") and n.endswith("mean")]
    for c in clients:
        x_tr, x_te = np.array(c.x_train), np.array(c.x_test)
        x_tr[:, drop] = 0
        x_te[:, drop] = 0
        c.x_train, c.x_test = x_tr, x_te

if any(p.startswith("ple") or p in ("fedavg", "trim1") for p in parts):
    for p in parts:
        if p == "fedavg":
            kw["defence"] = "fedavg"
        elif p == "trim1":
            kw["trim"] = 1
        elif p.startswith("ple"):  # piecewise-linear encoding: each feature split into bins at shared quantiles
            bins = int(p[3:])
            scale, _ = sim.shared_scale(clients, SimConfig(**kw), [])
            q = np.linspace(0, 1, bins + 1)
            edges = np.median(np.stack([np.quantile(scale.apply(np.asarray(c.x_train)), q, axis=0) for c in clients]), 0).T
            edges = torch.from_numpy(edges.astype(np.float32))

            class Ple(nn.Module):
                def __init__(self, _edges=None, edges=edges, bins=bins):
                    super().__init__()
                    self.register_buffer("lo", edges[:, :-1].clone())
                    self.register_buffer("width", (edges[:, 1:] - edges[:, :-1]).clamp_min(1e-4))
                    self.net = nn.Sequential(nn.Linear(NUM_FEATURES * (bins + 1), 128), nn.ReLU(), nn.Linear(128, 64), nn.ReLU(), nn.Linear(64, NUM_CLASSES))

                def forward(self, x):
                    enc = ((x.unsqueeze(2) - self.lo) / self.width).clamp(0, 1).flatten(1)
                    return self.net(torch.cat([x, enc], 1))

            sim.Detector = model_mod.Detector = Ple
            evaluate = sim.evaluate_cube
            sim.evaluate_cube = lambda m, cl, sc, _chunk=None, evaluate=evaluate: evaluate(m, cl, sc, 20_000)

if "mom" in parts:  # the server keeps momentum on the aggregated step (clients and the gate are unchanged)
    apply, state = sim.apply_round, {}

    def apply_round(w, stack, keep, sizes, defence, trim, krum_f, apply=apply, state=state):
        step = apply(w, stack, keep, sizes, defence, trim, krum_f) - w
        state["v"] = 0.6 * state.get("v", 0) + step
        return w + state["v"] * 0.7

    sim.apply_round = apply_round

if "central" in parts:
    x = np.concatenate([np.asarray(c.x_train) for c in clients])
    y = np.concatenate([np.asarray(c.y_train) for c in clients])
    scale, _ = sim.shared_scale(clients, SimConfig(**kw), [])
    xt, yt = torch.from_numpy(scale.apply(x)), torch.from_numpy(y.astype(np.int64))
    torch.manual_seed(seed)
    m = model_mod.Detector()
    opt = torch.optim.Adam(m.parameters(), lr=3e-3)
    loss = nn.CrossEntropyLoss(weight=sim.class_weights(yt))
    for epoch in range(20):
        for g in opt.param_groups:
            g["lr"] = 3e-3 * 0.1 ** (epoch / 19)
        order = torch.randperm(len(xt))
        for s in range(0, len(xt), 256):
            idx = order[s : s + 256]
            opt.zero_grad(set_to_none=True)
            loss(m(xt[idx]), yt[idx]).backward()
            opt.step()
    f = sim.summarise(sim.evaluate_cube(m.eval(), clients, scale), [])
    r = {"final": f, "elapsed_s": 0}
else:
    r = sim.run_simulation(clients, SimConfig(**kw), eval_every=1000)
f = r["final"]
row = {"variant": variant, "seed": seed, "macro_f1": f["macro_f1"], "merged": f["macro_f1_merged"], "attack_recall": f["attack_recall"],
       "benign_recall": f["benign_recall"], "recall": {k: round(v["recall"], 3) for k, v in f["per_class"].items()},
       "f1": {k: round(v["f1"], 3) for k, v in f["per_class"].items()}, "minutes": round(r["elapsed_s"] / 60, 1)}
with open((OUT_DIR / "variants.jsonl"), "a") as out:
    out.write(json.dumps(row) + "\n")
print(variant, seed, round(row["macro_f1"], 3), row["minutes"], "min", flush=True)


