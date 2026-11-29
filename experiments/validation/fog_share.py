"""Does a shared reference hold when two attackers share a fog node? Validation part only.

Neither idea has a setting to tune: both keep the gate's limits. Run `python -m experiments.validation.fog_share`.
Result (artifacts/results/validation/fog_share.json): neither is as good as the central gate across the attacks, so fog
with two attackers on one node stays a limit and the test part was not used.
"""
from __future__ import annotations

import json
from concurrent.futures import ProcessPoolExecutor

import torch

import bcfl_ids.simulator as sim
from bcfl_ids.config import FOG_OF, RUNTIME_DIR, SimConfig
from bcfl_ids.data import load_clients
from bcfl_ids.defences import fog_reference, score_updates
from bcfl_ids.simulator import run_simulation

CASES = (("none", []), ("sign_flip", [1, 2, 4]), ("label_flip", [1, 2, 4]), ("fang_trim", [1, 2, 4]), ("adaptive_gate", [1, 2, 4]))
MODES = {"central": dict(defence="proposed"), "fog": dict(defence="fog"), "fog_share": dict(defence="fog", fog_share=True), "fog_check": dict(defence="fog")}
_clients = None


def _init() -> None:
    global _clients
    torch.set_num_threads(2)
    _clients = load_clients(frac=0.05, split="val")


def _run(job: tuple) -> dict:
    (attack, ids), mode, seed = job
    original = sim.gate_round
    if mode == "fog_check":  # a node keeps its own verdicts unless its typical update itself fails against the shared reference
        def gate_round(stack, devices, defence, cos_min, ratio_max, fog_share=False):
            local = original(stack, devices, defence, cos_min, ratio_max, False)
            shared = original(stack, devices, defence, cos_min, ratio_max, True)
            groups = [[i for i, d in enumerate(devices) if FOG_OF[d] == g] for g in "ABC"]
            reference = fog_reference(stack, groups)
            out = list(local)
            for members in groups:
                if not score_updates(stack[members].median(dim=0).values.unsqueeze(0), cos_min, ratio_max, reference)[0].passed:
                    for i in members:
                        out[i] = shared[i]
            return out

        sim.gate_round = gate_round
    try:
        r = run_simulation(_clients, SimConfig(attack=attack, n_attackers=len(ids), attacker_ids=ids, seed=seed, **MODES[mode]), eval_every=20)
    finally:
        sim.gate_round = original
    f = r["final"]
    return {"attack": attack, "mode": mode, "seed": seed, "macro_f1": f["macro_f1"], "benign_recall": f["benign_recall"],
            "honest_rejected": r["false_reject_rate"], "attackers_rejected": r["attacker_reject_rate"]}


def main() -> None:
    jobs = [(c, m, s) for c in CASES for m in MODES for s in (101, 102)]
    out = RUNTIME_DIR / "validation"
    out.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(3, initializer=_init) as pool:
        rows = list(pool.map(_run, jobs))
    (out / "fog_share.json").write_text(json.dumps(rows, indent=1))
    for c, _ in CASES:
        for m in MODES:
            g = [r for r in rows if r["attack"] == c and r["mode"] == m]
            mean = lambda k: sum(r[k] or 0 for r in g) / len(g)
            print(f"{c:14} {m:10} f1={mean('macro_f1'):.3f} benign={mean('benign_recall'):.3f} honest_rejected={mean('honest_rejected'):.1%} attackers_rejected={mean('attackers_rejected'):.1%}", flush=True)


if __name__ == "__main__":
    main()
