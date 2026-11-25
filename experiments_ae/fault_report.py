"""Fault injection against the live federation, with numbers. Writes artifacts/results_lab/fault_injection.json.

Scenarios: an agent crashes, an agent hangs, the Flower bus fails, the chain goes down for a while and comes back, and the
coordinator process dies and restarts with a full outbox. Uses simple stand-in agents so the timings are about the machinery.
"""
from __future__ import annotations

import json
import tempfile
import time
from pathlib import Path

import numpy as np
import torch

from bcfl_ae.model import initial_weights
from bcfl_ids.config import ARTIFACTS_DIR
from live.chainqueue import BatchedChainLedger
from live.edge import ClientUpdate
from live.extractor import NAMES
from live.federation import Coordinator, LiveFederation, ModelRegistry
from live.scoring import ModelBundle

from .chain_latency import start_node, stop_node

OUT = ARTIFACTS_DIR / "results_lab"


def bundle() -> ModelBundle:
    return ModelBundle(initial_weights(0).numpy(), np.zeros(115, dtype=np.float32), np.ones(115, dtype=np.float32), 1.0, 5, {}, list(NAMES))


class Agent:
    def __init__(self, device, behaviour="ok"):
        self.device, self.behaviour = device, behaviour

    def ready(self):
        return True

    def make_update(self, w, cfg, n):
        if self.behaviour == "crash":
            raise RuntimeError("agent crashed")
        if self.behaviour == "hang":
            time.sleep(60)
        g = torch.Generator().manual_seed(self.device * 100 + n)
        return ClientUpdate(self.device, torch.randn(w.shape, generator=g) * 0.01, 500)

    def error_stats(self, w):
        return {"mean": 0.2, "std": 0.1, "q": {"0.95": 0.4, "0.99": 0.6, "0.995": 0.7, "0.999": 0.9}, "n": 100}

    def install(self, b):
        return 1


def run_round(fed: LiveFederation, t: float = 0.0, timeout: float = 90.0) -> dict:
    fed.next_round = 0.0
    fed.poll(t)
    deadline = time.time() + timeout
    while time.time() < deadline:
        for e in fed.poll(t):
            if e["type"] in ("round", "round_failed"):
                return e
        time.sleep(0.02)
    raise TimeoutError("round did not finish")


def fresh(agents, bus=None, ledger=None) -> LiveFederation:
    coord = Coordinator(bundle(), ModelRegistry(Path(tempfile.mkdtemp(prefix="fault_reg_"))), ledger=ledger)
    fed = LiveFederation(coord, {a.device: a for a in agents}, 10.0, 0.0, bus=bus)
    fed.agent_timeout = 3.0
    return fed


class DeadBus:
    def run_round(self, n):
        raise ConnectionError("bus is down")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    out: dict = {}

    t = time.time(); r = run_round(fresh([Agent(d) for d in range(1, 10)]))
    out["baseline"] = {"participants": len(r["participants"]), "seconds": round(time.time() - t, 2), "version": r["version"]}

    t = time.time(); r = run_round(fresh([Agent(d) for d in range(1, 9)] + [Agent(9, "crash")]))
    out["agent_crash"] = {"participants": len(r["participants"]), "left_out": r["failed_agents"], "round_published": r["version"] is not None, "seconds": round(time.time() - t, 2)}

    t = time.time(); r = run_round(fresh([Agent(d) for d in range(1, 9)] + [Agent(9, "hang")]))
    out["agent_hang"] = {"participants": len(r["participants"]), "left_out": r["failed_agents"], "round_published": r["version"] is not None, "round_seconds": round(time.time() - t, 2), "agent_timeout_s": 3.0}

    fed = fresh([Agent(d) for d in range(1, 9)], bus=DeadBus())
    r1 = run_round(fed); r2 = run_round(fed)
    out["bus_down"] = {"first_round": {"transport": r1["transport"], "published": r1["version"] is not None}, "second_round_within_cooldown": {"transport": r2["transport"], "published": r2["version"] is not None},
                       "fallbacks": fed.fallbacks}

    # chain down for a while, then back; rounds keep going meanwhile
    outbox = Path(tempfile.mkdtemp(prefix="fault_outbox_"))
    ledger = BatchedChainLedger("http://127.0.0.1:8593", outbox, retry_seconds=0.5, max_backoff=2.0)
    fed = fresh([Agent(d) for d in range(1, 10)], ledger=ledger)
    t0 = time.time(); rounds = [run_round(fed) for _ in range(5)]
    rounds_seconds = time.time() - t0
    time.sleep(2.5)
    down = {"rounds_completed_while_chain_down": sum(r["version"] is not None for r in rounds), "seconds_for_5_rounds": round(rounds_seconds, 2), "pending_jobs": ledger.pending(), "chain_online": ledger.online,
            "local_reputation_still_answers": ledger.reputation(1)}
    proc = start_node(8593, None)
    try:
        t1 = time.time()
        caught_up = ledger.flush(120)
        down.update({"caught_up": caught_up, "catch_up_seconds": round(time.time() - t1, 2), "consistent_with_local": ledger.verify()["consistent"], "failures_seen": ledger.failures})
        out["chain_down"] = down
        # coordinator process "dies" with a full outbox, then a new one replays it
        stop_node(proc)
        led2 = BatchedChainLedger("http://127.0.0.1:8593", Path(tempfile.mkdtemp(prefix="fault_outbox2_")), retry_seconds=0.5, max_backoff=2.0)
        fed2 = fresh([Agent(d) for d in range(1, 10)], ledger=led2)
        for _ in range(3):
            run_round(fed2)
        led2.close()
        pending_files = len(list(led2.outbox.glob("job_*.json")))
        proc = start_node(8593, None)
        t2 = time.time()
        led3 = BatchedChainLedger("http://127.0.0.1:8593", led2.outbox)
        ok = led3.flush(120)
        out["coordinator_restart_with_unsent_verdicts"] = {"jobs_on_disk_at_crash": pending_files, "replayed_after_restart": ok, "replay_seconds": round(time.time() - t2, 2),
                                                           "entries_on_chain": int(led3.contract.functions.entryCount().call()) if ok else None}
        led3.close()
    finally:
        ledger.close()
        stop_node(proc)
    (OUT / "fault_injection.json").write_text(json.dumps(out, indent=1, default=str))
    print(json.dumps(out, indent=1, default=str))


if __name__ == "__main__":
    main()
