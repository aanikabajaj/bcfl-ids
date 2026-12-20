"""Chain commits that never block a federated round, and survive the chain being down.

`BatchedChainLedger` has the same interface as the other ledgers (register, submit, anchor_model, reputation, on_probation).
Verdicts are applied at once to an in-memory mirror that follows the contract's rules exactly, so reputation answers are
instant. When a round is anchored, its verdicts and the model hash become one job for a background worker, which sends a
single `commitRound` transaction (see TrustLayerBatch.sol). Jobs are written to an outbox directory first: if the chain is
down the worker retries with back-off and the federation carries on; after a crash the outbox is replayed on restart.

The contract accepts one verdict per client per round. A replayed job that the chain already holds is therefore marked done
without being sent again. A job that contradicts what the chain holds can never succeed, so it is set aside in the outbox as
`rejected_*.json` instead of blocking the jobs behind it.
"""
from __future__ import annotations

import json
import threading
import time
from collections import deque
from pathlib import Path

import numpy as np

from bcfl_ids.config import BLOCKCHAIN_DIR, RUNTIME_DIR
from bcfl_ids.ledger import InMemoryLedger

ARTIFACT_BATCH = BLOCKCHAIN_DIR / "artifacts" / "contracts" / "TrustLayerBatch.sol" / "TrustLayerBatch.json"


def _b32(h: str) -> bytes:
    return bytes.fromhex(h[2:] if h.startswith("0x") else h)


class ChainConflict(Exception):
    """The chain already holds something else for a round this job writes."""


class BatchedChainLedger:
    backend = "chain-batched"

    def __init__(self, rpc_url: str = "http://127.0.0.1:8545", outbox: Path | None = None, retry_seconds: float = 1.0, max_backoff: float = 15.0, start_worker: bool = True) -> None:
        self.rpc_url, self.retry, self.max_backoff = rpc_url, retry_seconds, max_backoff
        self.outbox = Path(outbox) if outbox else RUNTIME_DIR / "chain_outbox"
        self.outbox.mkdir(parents=True, exist_ok=True)
        self.mirror = InMemoryLedger()
        self._rows: list[dict] = []
        self._new_clients: list[int] = []
        self._jobs: deque = deque()
        self._lock = threading.Lock()
        self._wake = threading.Event()
        self._stop = threading.Event()
        self._idle = threading.Event(); self._idle.set()
        self.w3 = self.contract = None
        self.address: str | None = None
        self.account: str | None = None   # the signing account; w3.eth.accounts[0] on the local chain, a real address with ensure_signing
        self.online = False
        self.last_error: str | None = None
        self.commits: list[dict] = []
        self.failures = 0
        self.rejected: list[dict] = []
        self._job_seq = 0
        self._registered_on_chain: set[int] = set()
        self._load_outbox()
        self.worker = threading.Thread(target=self._run, name="chain-commit", daemon=True)
        if start_worker:
            self.worker.start()

    # ------------------------------------------------------------------ ledger interface (instant, local)
    @property
    def domain(self) -> str:
        """The contract address, which device signatures are bound to. Needs the chain to be up: it connects now."""
        if self.contract is None:
            self._connect()
        self.mirror._domain = self.address
        return self.address

    def register(self, client_id: int, key: str | None = None) -> None:
        self.mirror.register(client_id, key)
        with self._lock:
            self._new_clients.append(int(client_id))

    def submit(self, round_no: int, client_id: int, score: int, update_hash: str, record_hash: str, signature: bytes | None = None) -> dict:
        entry = self.mirror.submit(round_no, client_id, score, update_hash, record_hash, signature)
        row = {"round": int(round_no), "client": int(client_id), "score": int(score), "update_hash": update_hash, "record_hash": record_hash}
        if signature:
            row["signature"] = signature.hex()
        with self._lock:
            self._rows.append(row)
        return entry

    def anchor_model(self, round_no: int, model_hash: str) -> None:
        self.mirror.anchor_model(round_no, model_hash)
        self._enqueue(round_no, model_hash)

    def commit_pending(self, round_no: int) -> None:
        """Send the verdicts of a round that produced no new model."""
        self._enqueue(round_no, None)

    def reputation(self, client_id: int) -> int:
        return self.mirror.reputation(client_id)

    def on_probation(self, client_id: int) -> bool:
        return self.mirror.on_probation(client_id)

    # ------------------------------------------------------------------ queue
    def _enqueue(self, round_no: int, model_hash: str | None) -> None:
        with self._lock:
            if not self._rows and not self._new_clients and not model_hash:
                return
            self._job_seq += 1
            job = {"id": f"{int(time.time() * 1000)}-{self._job_seq}", "round": int(round_no), "model": model_hash, "rows": self._rows, "new_clients": self._new_clients, "queued_at": time.time()}
            if self.mirror.device_keys:   # signing devices: kept in the job so a restart can still register them
                job["keys"] = {str(c): k for c, k in self.mirror.device_keys.items()}
                job["domain"] = self.mirror._domain
            self._rows, self._new_clients = [], []
            (self.outbox / f"job_{job['id']}.json").write_text(json.dumps(job))   # on disk before anything is attempted
            self._jobs.append(job)
            self._idle.clear()
        self._wake.set()

    def _load_outbox(self) -> None:
        for f in sorted(self.outbox.glob("job_*.json")):
            try:
                self._jobs.append(json.loads(f.read_text()))
                self._idle.clear()
            except Exception:
                continue

    def pending(self) -> int:
        with self._lock:
            return len(self._jobs)

    def flush(self, timeout: float = 30.0) -> bool:
        """Wait until every queued job is on the chain. False when the chain did not catch up in time or refused a job."""
        return self._idle.wait(timeout) and not self.rejected

    def close(self) -> None:
        self._stop.set(); self._wake.set()
        if self.worker.is_alive():
            self.worker.join(timeout=5)

    # ------------------------------------------------------------------ worker
    def _connect(self) -> None:
        from web3 import HTTPProvider, Web3

        from bcfl_ids.chain_wallet import ensure_signing

        # no built-in retries: this worker has its own back-off, and the default retry loop would hide a dead chain for seconds
        w3 = Web3(HTTPProvider(self.rpc_url, request_kwargs={"timeout": 10}, exception_retry_configuration=None))
        if not w3.is_connected():
            raise ConnectionError(f"no chain at {self.rpc_url}")
        w3, self.account = ensure_signing(w3)
        art = json.loads(ARTIFACT_BATCH.read_text())
        state_file = self.outbox / "contract.json"
        address = None
        if state_file.exists():
            saved = json.loads(state_file.read_text())
            if saved.get("rpc") == self.rpc_url and w3.eth.get_code(saved["address"]) not in (b"", b"\x00"):
                address = saved["address"]
        if address is None:                                   # first run, or the chain was reset: deploy a fresh contract
            factory = w3.eth.contract(abi=art["abi"], bytecode=art["bytecode"])
            receipt = w3.eth.wait_for_transaction_receipt(factory.constructor().transact({"from": self.account}), timeout=120)
            address = receipt.contractAddress
            state_file.write_text(json.dumps({"rpc": self.rpc_url, "address": address}))
            self._registered_on_chain = set()
        self.w3, self.address = w3, address
        self.contract = w3.eth.contract(address=address, abi=art["abi"])
        self.online = True

    def _send(self, call) -> dict:
        receipt = self.w3.eth.wait_for_transaction_receipt(call.transact({"from": self.account}), timeout=120)
        if receipt.status != 1:
            raise RuntimeError("transaction reverted")
        return {"tx_hash": receipt.transactionHash.hex(), "block": receipt.blockNumber, "gas": receipt.gasUsed}

    def _already_committed(self, job: dict) -> bool:
        """True when the chain holds exactly this job (it was sent, but a crash or time-out lost the receipt); False when it holds none
        of it. Raises ChainConflict when it holds something different."""
        rows = job["rows"]
        seen = [bool(self.contract.functions.recorded(r["round"], r["client"]).call()) for r in rows]
        anchored = bytes(self.contract.functions.modelHash(job["round"]).call())
        model_there = bool(job["model"]) and anchored != b"\x00" * 32
        if not any(seen) and not model_there:
            return False
        same_model = not job["model"] or anchored == _b32(job["model"])
        if all(seen) and same_model:
            held = {(e[0], e[1], e[2], bytes(e[6]), bytes(e[7])) for e in self.contract.functions.allEntries().call()}
            if all((r["round"], r["client"], r["score"], _b32(r["update_hash"]), _b32(r["record_hash"])) in held for r in rows):
                return True
        raise ChainConflict(f"the chain already holds different records for round {job['round']}")

    def _commit(self, job: dict) -> dict:
        if self.contract is None:
            self._connect()
        sent_at, gas, txs, last = time.time(), 0, 0, None
        rows = job["rows"]
        if job.get("domain") and job["domain"] != self.address:
            raise ChainConflict(f"round {job['round']} was signed for another contract than the one now on the chain")
        if self._already_committed(job):
            return {"job": job["id"], "round": job["round"], "rows": len(rows), "transactions": 0, "gas": 0, "block": None, "tx_hash": None,
                    "queue_to_confirmed_s": time.time() - job["queued_at"], "send_to_confirmed_s": 0.0, "attempts": job.get("attempts", 0) + 1}
        # clients this job introduces, plus any known client the (possibly freshly deployed) contract has not seen
        fresh = [c for c in sorted(set(job["new_clients"]) | set(self.mirror.rep)) if c not in self._registered_on_chain]
        if fresh:
            new = [c for c in fresh if self.contract.functions.reputation(c).call() == 0]     # a lost receipt may have registered them
            if new:
                keys = {**{int(c): k for c, k in job.get("keys", {}).items()}, **self.mirror.device_keys}
                signing, plain = [c for c in new if c in keys], [c for c in new if c not in keys]
                if plain:
                    last = self._send(self.contract.functions.registerClients(plain)); gas += last["gas"]; txs += 1
                if signing:
                    last = self._send(self.contract.functions.registerDevices(signing, [keys[c] for c in signing])); gas += last["gas"]; txs += 1
            self._registered_on_chain.update(fresh)
        model = _b32(job["model"]) if job["model"] else b"\x00" * 32
        if rows and all(r.get("signature") for r in rows):
            call = self.contract.functions.commitSignedRound(
                job["round"], model, [(r["round"], r["client"], r["score"], _b32(r["update_hash"]), _b32(r["record_hash"]), bytes.fromhex(r["signature"])) for r in rows])
        else:
            call = self.contract.functions.commitRound(
                job["round"], model, [r["round"] for r in rows], [r["client"] for r in rows], [r["score"] for r in rows],
                [_b32(r["update_hash"]) for r in rows], [_b32(r["record_hash"]) for r in rows])
        last = self._send(call)
        gas += last["gas"]; txs += 1
        done = time.time()
        return {"job": job["id"], "round": job["round"], "rows": len(rows), "transactions": txs, "gas": gas, "block": last["block"], "tx_hash": last["tx_hash"],
                "queue_to_confirmed_s": done - job["queued_at"], "send_to_confirmed_s": done - sent_at, "attempts": job.get("attempts", 0) + 1}

    def _run(self) -> None:
        backoff = self.retry
        while not self._stop.is_set():
            with self._lock:
                job = self._jobs[0] if self._jobs else None
                if job is None:
                    self._idle.set()   # under the lock: a round queued in between would otherwise be reported as flushed
            if job is None:
                self._wake.wait(0.5); self._wake.clear()
                continue
            try:
                result = self._commit(job)
            except ChainConflict as exc:           # retrying cannot help: keep the file for inspection and go on
                self.last_error = f"{type(exc).__name__}: {exc}"
                with self._lock:
                    self._jobs.popleft()
                    self.rejected.append({"job": job["id"], "round": job["round"], "reason": str(exc)})
                try:
                    (self.outbox / f"job_{job['id']}.json").replace(self.outbox / f"rejected_{job['id']}.json")
                except FileNotFoundError:
                    pass
                continue
            except Exception as exc:               # chain down, reverted, timed out: keep the job, retry later
                self.failures += 1
                self.online = False
                self.contract = None
                self.last_error = f"{type(exc).__name__}: {exc}"
                job["attempts"] = job.get("attempts", 0) + 1
                self._stop.wait(backoff)
                backoff = min(self.max_backoff, backoff * 2)
                continue
            backoff = self.retry
            with self._lock:
                self._jobs.popleft()
                self.commits.append(result)
            try:
                (self.outbox / f"job_{job['id']}.json").unlink()
            except FileNotFoundError:
                pass

    # ------------------------------------------------------------------ inspection
    def status(self) -> dict:
        lat = [c["queue_to_confirmed_s"] for c in self.commits]
        return {"backend": self.backend, "online": self.online, "address": self.address, "pending_jobs": self.pending(), "committed_jobs": len(self.commits), "failures": self.failures, "rejected_jobs": len(self.rejected),
                "last_error": self.last_error, "transactions": sum(c["transactions"] for c in self.commits), "gas": sum(c["gas"] for c in self.commits),
                "commit_latency_s": ({"p50": float(np.percentile(lat, 50)), "p95": float(np.percentile(lat, 95)), "max": float(max(lat))} if lat else None)}

    def verify(self) -> dict:
        """Compare the chain with the local mirror. Only meaningful once the queue is empty."""
        if self.contract is None:
            return {"consistent": False, "reason": "chain unreachable", "pending_jobs": self.pending()}
        mism = [{"client": c, "chain": int(self.contract.functions.reputation(c).call()), "local": rep} for c, rep in self.mirror.rep.items() if int(self.contract.functions.reputation(c).call()) != rep]
        on_chain = int(self.contract.functions.entryCount().call())
        return {"consistent": not mism and on_chain == len(self.mirror.entries) and self.pending() == 0, "mismatches": mism, "entries_on_chain": on_chain,
                "entries_local": len(self.mirror.entries), "pending_jobs": self.pending()}

    @property
    def entries(self) -> list[dict]:
        if self.contract is None:
            return []
        return [{"round": e[0], "client": e[1], "score": e[2], "accepted": e[3], "rep_before": e[4], "rep_after": e[5],
                 "update_hash": "0x" + e[6].hex().removeprefix("0x"), "record_hash": "0x" + e[7].hex().removeprefix("0x")} for e in self.contract.functions.allEntries().call()]

    @property
    def models(self) -> list[dict]:
        return self.mirror.models

    def chain_model_hash(self, round_no: int, wait: float = 3.0) -> str | None:
        """The model hash of `round_no` as the contract holds it, once this process's commit of it is confirmed; None until then or if the
        chain cannot be read. Waits at most `wait` seconds."""
        deadline = time.time() + wait
        while True:
            with self._lock:
                done = any(c["round"] == round_no for c in self.commits)
                queued = any(j["round"] == round_no for j in self._jobs)
            if done and not queued and self.contract is not None:
                try:
                    h = self.contract.functions.modelHash(round_no).call().hex().removeprefix("0x")
                except Exception:
                    return None
                return "0x" + h if h.strip("0") else None
            if time.time() >= deadline or not self.online and self.failures:
                return None
            time.sleep(0.05)

    def info(self) -> dict:
        return self.status()
