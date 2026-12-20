"""Batched, non-blocking chain commits against a real Hardhat node, including the chain going down and coming back."""
import os
import shutil
import socket
import subprocess
import threading
import time

import pytest

from bcfl_ids import config as C
from bcfl_ids.chain import audit
from bcfl_ids.ledger import InMemoryLedger, canonical_hash, sha256_hex
from live.chainqueue import ARTIFACT_BATCH, BatchedChainLedger

PORT = 8598
RPC = f"http://127.0.0.1:{PORT}"
NODE_MODULES = C.BLOCKCHAIN_DIR / "node_modules"
pytestmark = pytest.mark.skipif(not NODE_MODULES.exists() or not ARTIFACT_BATCH.exists() or not shutil.which("npx"), reason="blockchain tools not installed")


def start_node():
    env = {**os.environ, "HARDHAT_DISABLE_TELEMETRY_PROMPT": "true"}
    proc = subprocess.Popen([shutil.which("npx"), "hardhat", "node", "--hostname", "127.0.0.1", "--port", str(PORT)], cwd=C.BLOCKCHAIN_DIR, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, env=env)
    deadline = time.time() + 60
    while time.time() < deadline:
        with socket.socket() as s:
            s.settimeout(0.3)
            if s.connect_ex(("127.0.0.1", PORT)) == 0:
                return proc
        time.sleep(0.3)
    proc.kill()
    pytest.fail("Hardhat node did not start")


def stop_node(proc):
    if os.name == "nt":
        subprocess.run(["taskkill", "/PID", str(proc.pid), "/T", "/F"], capture_output=True)
    else:
        proc.terminate()
    proc.wait(timeout=10)


def round_of(ledger, n, clients, scores):
    """What the coordinator does in a round: a verdict per client, then the model anchor."""
    records = []
    for c, s in zip(clients, scores):
        rec = {"round": n, "client": c, "cosine": 0.5, "norm_ratio": 1.0, "score": s, "gate_passed": s >= 50, "on_probation": False, "included": s >= 50, "reason": "t", "update_hash": sha256_hex(f"u{n}{c}".encode())}
        entry = ledger.submit(n, c, s, rec["update_hash"], canonical_hash(rec))
        records.append({**rec, "record_hash": canonical_hash(rec), "rep_after": entry["rep_after"]})
    ledger.anchor_model(n, sha256_hex(f"m{n}".encode()))
    return records


@pytest.fixture()
def node():
    proc = start_node()
    yield proc
    stop_node(proc)


def test_one_transaction_per_round_and_same_reputation_as_the_memory_ledger(node, tmp_path):
    led, mem = BatchedChainLedger(RPC, tmp_path / "outbox"), InMemoryLedger()
    clients = [1, 2, 3, 4, 5, 6, 7, 8, 9]
    for c in clients:
        led.register(c); mem.register(c)
    all_records = []
    for n in range(1, 7):
        scores = [90, 85, 80, 10, 95, 20, 70, 60, 100] if n % 2 else [90, 85, 80, 0, 95, 5, 70, 60, 100]
        all_records += round_of(led, n, clients, scores)
        for c, s in zip(clients, scores):
            mem.submit(n, c, s, "0x" + "00" * 32, "0x" + "00" * 32)
    assert led.flush(60), led.last_error
    st = led.status()
    assert st["committed_jobs"] == 6 and st["pending_jobs"] == 0
    assert st["transactions"] == 7, "6 round commits plus one registration of all clients"
    v = led.verify()
    assert v["consistent"], v
    assert {c: led.reputation(c) for c in clients} == {c: mem.reputation(c) for c in clients}
    assert audit(all_records, led.entries)["valid"]
    led.close()


def test_chain_down_does_not_block_rounds_and_catches_up(tmp_path):
    led = BatchedChainLedger(RPC, tmp_path / "outbox", retry_seconds=0.2, max_backoff=0.5)   # no node is running
    for c in (1, 2, 3):
        led.register(c)
    t0 = time.time()
    for n in range(1, 4):
        round_of(led, n, [1, 2, 3], [90, 10, 80])
    assert time.time() - t0 < 1.0, "recording rounds must not wait for the chain"
    deadline = time.time() + 15
    while led.failures < 1 and time.time() < deadline:     # a refused connection takes about 2 s to be reported on Windows
        time.sleep(0.2)
    assert not led.flush(0.5) and led.pending() == 3 and not led.online and led.failures >= 1
    assert led.reputation(2) == 70 - 30                                # local answers stay correct while the chain is away
    assert len(list((tmp_path / "outbox").glob("job_*.json"))) == 3     # the jobs are on disk
    proc = start_node()
    try:
        assert led.flush(60), led.last_error
        assert led.online and led.verify()["consistent"]
        assert led.status()["commit_latency_s"]["max"] > 1.0            # the first rounds waited for the chain
        assert not list((tmp_path / "outbox").glob("job_*.json"))
    finally:
        led.close(); stop_node(proc)


def test_round_queued_while_the_worker_goes_idle_is_not_reported_flushed(tmp_path):
    led = BatchedChainLedger(RPC, tmp_path / "outbox", retry_seconds=0.2, max_backoff=0.5, start_worker=False)   # no node is running
    going_idle, set_idle = threading.Event(), led._idle.set

    def slow_set_idle():                  # hold the worker between seeing an empty queue and saying it is idle
        going_idle.set(); time.sleep(0.3); set_idle()

    led._idle.set = slow_set_idle
    led.worker.start()
    assert going_idle.wait(5)
    led.register(1)
    round_of(led, 1, [1], [90])
    time.sleep(0.5)
    try:
        assert led.pending() == 1 and not led.flush(0.1), "a queued round must not count as flushed"
    finally:
        led.close()


def test_outbox_is_replayed_after_a_crash(tmp_path):
    first = BatchedChainLedger(RPC, tmp_path / "outbox", retry_seconds=0.2, max_backoff=0.5)
    for c in (1, 2):
        first.register(c)
    round_of(first, 1, [1, 2], [90, 80])
    first.close()                                                       # the process "crashes" with the job unsent
    assert len(list((tmp_path / "outbox").glob("job_*.json"))) == 1
    proc = start_node()
    try:
        second = BatchedChainLedger(RPC, tmp_path / "outbox")
        assert second.flush(60), second.last_error
        assert second.status()["committed_jobs"] == 1
        assert int(second.contract.functions.entryCount().call()) == 2
        second.close()
    finally:
        stop_node(proc)


def test_a_resent_job_is_not_recorded_twice_and_a_conflicting_one_is_set_aside(node, tmp_path):
    outbox = tmp_path / "outbox"
    first = BatchedChainLedger(RPC, outbox, start_worker=False)
    for c in (1, 2):
        first.register(c)
    round_of(first, 1, [1, 2], [90, 10])
    (job_file,) = outbox.glob("job_*.json")
    sent = job_file.read_text()
    first._commit(first._jobs[0])                       # mined, then the process dies before the file is removed

    second = BatchedChainLedger(RPC, outbox)
    assert second.flush(60), second.last_error
    assert second.commits[0]["transactions"] == 0 and second.status()["rejected_jobs"] == 0
    assert int(second.contract.functions.entryCount().call()) == 2
    assert second.contract.functions.reputation(2).call() == 60          # punished once, not twice
    second.close()

    job_file.write_text(sent.replace('"score": 10', '"score": 95'))      # the same round with a different verdict
    third = BatchedChainLedger(RPC, outbox)
    assert not third.flush(10) and third.pending() == 0
    assert third.status()["rejected_jobs"] == 1 and len(list(outbox.glob("rejected_*.json"))) == 1
    assert int(third.contract.functions.entryCount().call()) == 2
    third.close()
