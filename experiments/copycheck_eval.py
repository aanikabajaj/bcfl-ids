"""The proposed defence plus a copy check, against every attack, on the test split.

The check rejects any update that is more than 0.9 alike (cosine) to another device's, in this round or in the sum so far
of each device's departures from the median update. It resembles FoolsGold (Fung et al., 2020), which weighs down clients
whose update histories are alike. It was chosen on the validation split. It only catches attackers who resemble each
other: "adaptive_disguised" has each attacker add its own fixed difference, which gets past it.
It lives here, not in the package, so the defence itself is unchanged.
"""
from __future__ import annotations

import json
import multiprocessing as mp

import torch

import bcfl_ids.simulator as sim
from bcfl_ids.config import ATTACKS, RESULTS_DIR, SimConfig
from bcfl_ids.data import load_clients
from bcfl_ids.defences import GateVerdict

from .common import compact

LIMIT, DISGUISE = 0.9, 0.4  # honest devices stayed at or below 0.87 alike on validation data
OUT = RESULTS_DIR / "copycheck_eval.jsonl"
_clients = None


def _alike(rows: torch.Tensor) -> list[float]:
    unit = rows / rows.norm(dim=1, keepdim=True).clamp_min(1e-12)
    cos = unit @ unit.T
    cos.fill_diagonal_(-1)
    return cos.max(1).values.tolist()


def run_one(clients, attack: str, seed: int, bins: int = 0) -> dict:
    disguised = attack == "adaptive_disguised"
    cfg = SimConfig(attack="adaptive_gate" if disguised else attack, n_attackers=0 if attack == "none" else 3, defence="proposed", seed=seed, bins=bins)
    attackers = sim.choose_attackers(cfg)
    original, summed = sim.gate_round, {}

    def gate_round(stack, devices, defence, cos_min, ratio_max, *rest):
        if disguised:  # in place: this same stack is what gets aggregated
            for i, d in enumerate(devices):
                if d in attackers:
                    noise = torch.randn(stack.shape[1], generator=torch.Generator().manual_seed(seed * 100 + d))
                    stack[i] = stack[i] + DISGUISE * stack[i].norm() * noise / noise.norm()
        verdicts = original(stack, devices, defence, cos_min, ratio_max, *rest)
        departure = stack - stack.median(0).values
        for i, d in enumerate(devices):
            summed[d] = summed.get(d, 0) + departure[i]
        now, over_time = _alike(stack), _alike(torch.stack([summed[d] for d in devices]))
        return [v if max(a, b) <= LIMIT else GateVerdict(v.cosine, v.norm_ratio, False, min(v.score, 40), "nearly a copy of another device's updates")
                for v, a, b in zip(verdicts, now, over_time)]

    sim.gate_round = gate_round
    try:
        result = compact(sim.run_simulation(clients, cfg, eval_every=cfg.rounds))
    finally:
        sim.gate_round = original
    return {**result, "label": attack}


def _init() -> None:
    global _clients
    torch.set_num_threads(2)
    _clients = load_clients(frac=0.05, split="test")


def _run(job: tuple) -> dict:
    return run_one(_clients, *job)


def main() -> None:
    done = set()
    if OUT.exists():
        for line in OUT.read_text().splitlines():
            r = json.loads(line)
            done.add((r["label"], r["config"]["seed"]))
    jobs = [(a, s) for s in (1, 2, 3) for a in (*ATTACKS, "adaptive_disguised") if (a, s) not in done]
    print(f"{len(done)} done, {len(jobs)} to run", flush=True)
    with mp.get_context("spawn").Pool(3, initializer=_init) as pool, OUT.open("a") as f:
        for i, r in enumerate(pool.imap_unordered(_run, jobs), 1):
            f.write(json.dumps(r) + "\n")
            f.flush()
            print(f"{i}/{len(jobs)} {r['label']}/s{r['config']['seed']} f1={r['final']['macro_f1']:.3f}", flush=True)


if __name__ == "__main__":
    main()
