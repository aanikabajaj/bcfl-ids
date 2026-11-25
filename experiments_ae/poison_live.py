"""Live poisoning study: compromised edge agents inside the live federated loop, on the lab test window.

For each attack and number of compromised agents (always among the devices that take part in rounds), run the full live
pipeline (packets, agents, trust gate, reputation, trimmed mean, hot swap) and measure what the gate did and what happened
to detection. Writes artifacts/results_lab/poison_live.json. Slow (about 40 s a run).
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

from bcfl_ids.config import ARTIFACTS_DIR
from live.lab_run import Run

OUT = ARTIFACTS_DIR / "results_lab"
ATTACKS = ("sign_flip", "scaling", "random", "evade", "flip")
GROUPS = ([8], [4, 8], [5, 6, 8])
ANCHOR_PRIMARY = False
ANCHOR_ROWS = 0   # set by --anchor-rows: trusted normal rows per device held by the coordinator
PEER_MIN = None   # --peer-min
REPLAY_ROWS = 0   # --attack-replay-rows
ATTACK_MIN = 0.9  # --attack-min
RANK_MIN = None   # --rank-min
ATTACK_GAP = None  # --attack-gap
REG_NAME = "run"  # registry folder suffix (= --name), so two studies can run side by side
ANCHOR_OWN = False   # --anchor-own: test each update on its own device's trusted rows
ANCHOR_MAX = 1.25    # --anchor-max
MIN_ROWS = 500       # --min-rows: training rows an agent needs before it takes part in a round
SECONDS = 600.0      # --seconds: stream seconds per run
ROUND_SECONDS = 100.0  # --round-seconds
UPDATE_ROWS = 0      # --update-rows: cap on the rows an update is trained on


def args(attack: str, attackers: list[int], registry: str) -> argparse.Namespace:
    return argparse.Namespace(model=str(ARTIFACTS_DIR / "ae_lab"), split="test", devices=None, speed=100.0, tick=0.1, seconds=SECONDS, hours=0.0, endless=False, federate=True,
                              round_seconds=ROUND_SECONDS, registry=registry, threshold_mode="global", lr=1e-4, seed=0, attack=attack, attackers=[str(a) for a in attackers],
                              chain_rpc="", log="", log_every=60.0, out="", anchor_rows=ANCHOR_ROWS, retention_min=0.0, anchor_primary=ANCHOR_PRIMARY,
                              peer_min=PEER_MIN, attack_replay_rows=REPLAY_ROWS, attack_min=ATTACK_MIN, rank_min=RANK_MIN, attack_gap=ATTACK_GAP,
                              anchor_own=ANCHOR_OWN, anchor_max=ANCHOR_MAX, min_rows=MIN_ROWS, update_rows=UPDATE_ROWS)


def one(attack: str, attackers: list[int]) -> dict:
    reg = ARTIFACTS_DIR / f"registry_poison_{REG_NAME}"
    if reg.exists():
        shutil.rmtree(reg)
    res = Run(args(attack, attackers, str(reg))).run()
    rounds = res["rounds"]
    att_rej = att_total = hon_rej = hon_total = 0
    for r in rounds:
        for d in r.get("participants", []):
            rejected = d in r.get("rejected", [])
            if d in attackers:
                att_total += 1; att_rej += rejected
            else:
                hon_total += 1; hon_rej += rejected
    rep = rounds[-1]["reputation"] if rounds else {}
    return {"attack": attack, "attackers": attackers, "rounds": len(rounds),
            "attacker_updates_rejected": att_rej / att_total if att_total else None, "honest_updates_rejected": hon_rej / hon_total if hon_total else None,
            "attackers_in_rounds": att_total, "final_reputation_attackers": {str(d): rep.get(str(d)) for d in attackers},
            "final_reputation_honest_mean": (sum(v for k, v in rep.items() if int(k) not in attackers) / max(1, sum(1 for k in rep if int(k) not in attackers))) if rep else None,
            "detection": res["smoothed"]["detection_rate"], "false_positive_rate": res["smoothed"]["false_positive_rate"],
            "per_family_detection": res["smoothed"]["per_family_detection"], "final_threshold": rounds[-1].get("threshold") if rounds else None}


def main() -> None:
    global ANCHOR_ROWS, ANCHOR_PRIMARY, PEER_MIN, REPLAY_ROWS, ATTACK_MIN, REG_NAME, RANK_MIN, ATTACK_GAP, ANCHOR_OWN, ANCHOR_MAX, MIN_ROWS, SECONDS, ROUND_SECONDS, GROUPS, UPDATE_ROWS
    ap = argparse.ArgumentParser()
    ap.add_argument("--anchor-own", action="store_true", help="test each update on the trusted rows of its own device")
    ap.add_argument("--update-rows", type=int, default=0)
    ap.add_argument("--anchor-max", type=float, default=1.25)
    ap.add_argument("--min-rows", type=int, default=500)
    ap.add_argument("--seconds", type=float, default=600.0)
    ap.add_argument("--round-seconds", type=float, default=100.0)
    ap.add_argument("--groups", default="", help="compromised device groups, e.g. '8;4,8;5,6,8' (default: the three standard groups)")
    ap.add_argument("--attack-gap", type=float, default=None)
    ap.add_argument("--attacks", nargs="*", default=None, help="subset of attacks to run (default all four)")
    ap.add_argument("--control", action="store_true", help="also run each group with honest-behaving 'compromised' agents, the like-for-like baseline")
    ap.add_argument("--no-control", action="store_true", help="skip the run with no compromised agent")
    ap.add_argument("--rank-min", type=float, default=None)
    ap.add_argument("--peer-min", type=float, default=None)
    ap.add_argument("--attack-replay-rows", type=int, default=0)
    ap.add_argument("--attack-min", type=float, default=0.9)
    ap.add_argument("--anchor-rows", type=int, default=0)
    ap.add_argument("--anchor-primary", action="store_true")
    ap.add_argument("--name", default="poison_live")
    cli = ap.parse_args()
    ANCHOR_ROWS = cli.anchor_rows
    ANCHOR_PRIMARY = cli.anchor_primary
    PEER_MIN, REPLAY_ROWS, ATTACK_MIN, REG_NAME, RANK_MIN = cli.peer_min, cli.attack_replay_rows, cli.attack_min, cli.name, cli.rank_min
    ATTACK_GAP = cli.attack_gap
    ANCHOR_OWN, ANCHOR_MAX, MIN_ROWS, SECONDS, ROUND_SECONDS = cli.anchor_own, cli.anchor_max, cli.min_rows, cli.seconds, cli.round_seconds
    UPDATE_ROWS = cli.update_rows
    if cli.groups:
        GROUPS = tuple([int(x) for x in g.split(",")] for g in cli.groups.split(";"))
    OUT.mkdir(parents=True, exist_ok=True)
    results = []
    attacks = tuple(cli.attacks) if cli.attacks else ATTACKS
    runs = ([("", [])] if not cli.no_control else []) + [(a, g) for g in GROUPS for a in (("honest",) if cli.control else ()) + attacks]
    for attack, group in runs:
        r = one(attack, group)
        results.append(r)
        print(json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items() if k != "per_family_detection"}), flush=True)
        (OUT / f"{cli.name}.json").write_text(json.dumps({"window": "lab test, first 600 stream seconds, rounds every 100 s", "anchor_rows_per_device": ANCHOR_ROWS, "runs": results}, indent=1))


if __name__ == "__main__":
    main()
