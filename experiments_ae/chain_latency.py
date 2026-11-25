"""Chain commit cost per federated round: one transaction per verdict (the original ledger) against one per round (batched).

Two local chains: one that mines instantly, one that mines a block per second (a stand-in for a real chain's block time).
Nine clients, ten rounds. Writes artifacts/results_lab/chain_latency.json.
"""
from __future__ import annotations

import json
import os
import shutil
import socket
import subprocess
import time

import numpy as np

from bcfl_ids.chain import ChainLedger
from bcfl_ids.config import ARTIFACTS_DIR, BLOCKCHAIN_DIR
from bcfl_ids.ledger import canonical_hash, sha256_hex
from live.chainqueue import BatchedChainLedger

OUT = ARTIFACTS_DIR / "results_lab"
CLIENTS, ROUNDS = list(range(1, 10)), 10


def start_node(port: int, config: str | None):
    cmd = [shutil.which("npx"), "hardhat", "node", "--hostname", "127.0.0.1", "--port", str(port)] + (["--config", config] if config else [])
    proc = subprocess.Popen(cmd, cwd=BLOCKCHAIN_DIR, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, env={**os.environ, "HARDHAT_DISABLE_TELEMETRY_PROMPT": "true"})
    deadline = time.time() + 90
    while time.time() < deadline:
        with socket.socket() as s:
            s.settimeout(0.3)
            if s.connect_ex(("127.0.0.1", port)) == 0:
                return proc
        time.sleep(0.3)
    proc.kill()
    raise RuntimeError("node did not start")


def stop_node(proc) -> None:
    subprocess.run(["taskkill", "/PID", str(proc.pid), "/T", "/F"], capture_output=True) if os.name == "nt" else proc.terminate()


def verdicts(n: int) -> list[tuple[int, int, str, str]]:
    out = []
    for c in CLIENTS:
        score = 15 if c in (4, 6) and n % 3 == 0 else 90
        rec = {"round": n, "client": c, "score": score}
        out.append((c, score, sha256_hex(f"u{n}-{c}".encode()), canonical_hash(rec)))
    return out


def per_transaction(rpc: str) -> dict:
    led = ChainLedger(rpc)
    t0 = time.time()
    for c in CLIENTS:
        led.register(c)
    setup = time.time() - t0
    rounds = []
    for n in range(1, ROUNDS + 1):
        t = time.time()
        for c, score, uh, rh in verdicts(n):
            led.submit(n, c, score, uh, rh)
        led.anchor_model(n, sha256_hex(f"m{n}".encode()))
        rounds.append(time.time() - t)
    return {"caller_blocked_per_round_s": rounds, "setup_s": setup, "transactions": led.tx_count, "gas": led.gas_used}


def batched(rpc: str, outbox) -> dict:
    led = BatchedChainLedger(rpc, outbox)
    for c in CLIENTS:
        led.register(c)
    blocked = []
    for n in range(1, ROUNDS + 1):
        t = time.time()
        for c, score, uh, rh in verdicts(n):
            led.submit(n, c, score, uh, rh)
        led.anchor_model(n, sha256_hex(f"m{n}".encode()))
        blocked.append(time.time() - t)
        time.sleep(0.05)
    ok = led.flush(180)
    st = led.status()
    out = {"caller_blocked_per_round_s": blocked, "transactions": st["transactions"], "gas": st["gas"], "queue_to_confirmed_s": [c["queue_to_confirmed_s"] for c in led.commits],
           "all_committed": ok, "consistent_with_local_mirror": led.verify()["consistent"]}
    led.close()
    return out


def summarise(d: dict) -> dict:
    b = np.asarray(d["caller_blocked_per_round_s"])
    out = {"transactions": d["transactions"], "gas": d["gas"], "round_blocked_s": {"median": float(np.median(b)), "p95": float(np.percentile(b, 95)), "max": float(b.max())}}
    if "queue_to_confirmed_s" in d:
        q = np.asarray(d["queue_to_confirmed_s"])
        out["commit_confirmed_after_s"] = {"median": float(np.median(q)), "p95": float(np.percentile(q, 95)), "max": float(q.max())}
        out["all_committed"], out["consistent_with_local_mirror"] = d["all_committed"], d["consistent_with_local_mirror"]
    return out


def main() -> None:
    import tempfile

    OUT.mkdir(parents=True, exist_ok=True)
    result = {"clients": len(CLIENTS), "rounds": ROUNDS, "note": "per-transaction = the original ChainLedger (waits for every receipt); batched = live.chainqueue.BatchedChainLedger"}
    for name, port, cfg in (("instant_blocks", 8591, None), ("one_second_blocks", 8592, "hardhat.interval.config.js")):
        proc = start_node(port, cfg)
        try:
            rpc = f"http://127.0.0.1:{port}"
            a = per_transaction(rpc)
            b = batched(rpc, tempfile.mkdtemp(prefix="outbox_"))
            result[name] = {"per_transaction": summarise(a), "batched": summarise(b)}
            print(name, json.dumps(result[name], indent=1), flush=True)
        finally:
            stop_node(proc)
    (OUT / "chain_latency.json").write_text(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
