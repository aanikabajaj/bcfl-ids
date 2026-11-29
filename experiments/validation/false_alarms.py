"""False alarms on VALIDATION only. Each device's validation rows, per class, are cut in two by time: the first half
chooses the benign-logit offset, the second half is scored. Usage: python -m experiments.validation.false_alarms <bins> <attack> <seed> [median|fourth]

median: the offset is the middle of the devices' suggestions. fourth: the fourth highest."""
import json
import sys

import numpy as np
import torch

from bcfl_ids.config import DEVICE_IDS, NUM_CLASSES, SimConfig
from bcfl_ids.data import load_clients
from bcfl_ids.metrics import summarise
from bcfl_ids.model import Detector, load_flat
from bcfl_ids.simulator import ClientData, run_simulation

from bcfl_ids.config import RUNTIME_DIR

OUT_DIR = RUNTIME_DIR / "validation"  # new runs go here; the recorded ones are in artifacts/results/validation
OUT_DIR.mkdir(parents=True, exist_ok=True)

TARGETS = (0.005, 0.002, 0.001)  # false-alarm rate aimed for on the calibration half

if __name__ == "__main__":
    bins, attack, seed = int(sys.argv[1]), sys.argv[2], int(sys.argv[3])
    rule = sys.argv[4] if len(sys.argv) > 4 else "median"
    torch.set_num_threads(2)
    clients = load_clients(frac=0.05, split="val")
    calib, score = {}, []
    for c in clients:
        y = np.asarray(c.y_test)
        first = np.zeros(len(y), bool)
        for k in np.unique(y):
            idx = np.flatnonzero(y == k)
            first[idx[: len(idx) // 2]] = True
        x = np.asarray(c.x_test)
        calib[c.device] = x[first & (y == 0)]
        score.append(ClientData(c.device, c.x_train, c.y_train, x[~first], y[~first]))
    cfg = SimConfig(bins=bins, seed=seed, attack=attack, n_attackers=0 if attack == "none" else 3)
    r = run_simulation(score, cfg, eval_every=1000)
    attackers = r["config"]["attacker_ids"]
    model = Detector(r["edges"])
    load_flat(model, r["weights"])
    scale = r["scale"]

    @torch.no_grad()
    def logits(x):
        return torch.cat([model(torch.from_numpy(scale.apply(x[s : s + 20_000]))) for s in range(0, len(x), 20_000)])

    # each device says how far its attack scores rise above benign on its own normal traffic
    gaps = {}
    for d, x in calib.items():
        z = logits(x)
        gaps[d] = (z[:, 1:].max(1).values - z[:, 0]).numpy()
    cubes = {}
    z_all = {c.device: (logits(c.x_test), np.asarray(c.y_test).astype(np.int64)) for c in score}
    out = {"bins": bins, "attack": attack, "seed": seed}
    for target in (None, *TARGETS):
        offset = 0.0 if target is None else max(0.0, float(np.median([np.quantile(g, 1 - target) for g in gaps.values()]) if rule == "median" else sorted(np.quantile(g, 1 - target) for g in gaps.values())[-4]))
        cube = np.zeros((len(DEVICE_IDS), NUM_CLASSES, NUM_CLASSES), np.int64)
        for d, (z, y) in z_all.items():
            z = z.clone()
            z[:, 0] += offset
            np.add.at(cube[DEVICE_IDS.index(d)], (y, z.argmax(1).numpy()), 1)
        m = summarise(cube, attackers)
        out["off" if target is None else str(target)] = {k: m[k] for k in ("macro_f1", "macro_f1_merged", "attack_recall", "benign_recall", "worst_device_benign_recall")} | {"offset": offset}
    with open((OUT_DIR / f"false_alarms_{rule}.jsonl"), "a") as f:
        f.write(json.dumps(out) + "\n")
    print(bins, attack, seed, "done", flush=True)
