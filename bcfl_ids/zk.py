"""Zero-knowledge proofs that a device's update is within a size limit (docs/ZK_FEASIBILITY.md), through Circom and snarkjs.

The update is rounded to 16-bit integers with a step the server announces and proved to have squared length at most a bound. Two
layouts: SINGLE, one proof for the whole update (the detector's 23,819 numbers), and CHUNKED, proofs of 4,000 numbers each (the last
padded with zeros), which need a much smaller key. Each proof carries a Poseidon commitment to what it covers, which whoever holds the
update can recompute (`commit`). Optional: needs the compiler's output in zk/build (zk/scripts/build.ps1).
"""
from __future__ import annotations

import json
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .config import ROOT

K = 16  # bits per number
CHUNK = 4000
UPDATE_SIZE = 23819   # numbers in the detector's update (the model's parameters); the single-proof circuit is built for exactly this
ZK_DIR = ROOT / "zk"
BUILD = ZK_DIR / "build"
TOOL = ZK_DIR / "scripts" / "zk_tool.cjs"
LIMIT = (1 << (K - 1)) - 1


@dataclass(frozen=True)
class Layout:
    """How an update is covered by proofs, and which circuit, keys and verifier contract go with it."""

    name: str
    size: int | None          # None: chunks of CHUNK numbers; otherwise one proof for an update of this many numbers
    prove_wasm: Path
    prove_key: Path
    verify_key: Path
    commit_wasm: Path
    verifier_file: str        # blockchain/contracts/<file>.sol and the contract inside it
    verifier_contract: str

    @property
    def width(self) -> int:
        return self.size or CHUNK


CHUNKED = Layout("chunks", None, BUILD / "n4000" / "main_js" / "main.wasm", BUILD / "n4000" / "key.zkey", BUILD / "n4000" / "vkey.json",
                 BUILD / "commit4000" / "commit_only_js" / "commit_only.wasm", "NormVerifier", "Groth16Verifier")
SINGLE = Layout("single", UPDATE_SIZE, BUILD / f"n{UPDATE_SIZE}" / "main_js" / "main.wasm", BUILD / f"n{UPDATE_SIZE}" / "key.zkey",
                BUILD / f"n{UPDATE_SIZE}" / "vkey.json", BUILD / f"commit{UPDATE_SIZE}" / "commit_only_js" / "commit_only.wasm",
                "SingleNormVerifier", "SingleNormVerifier")
LAYOUTS = {CHUNKED.name: CHUNKED, SINGLE.name: SINGLE}


def available(layout: Layout = CHUNKED) -> bool:
    return all(p.exists() for p in (layout.prove_wasm, layout.prove_key, layout.verify_key, layout.commit_wasm, TOOL, ZK_DIR / "node_modules" / "snarkjs"))

def choose_step(updates: np.ndarray) -> float:
    """A step so that 99.9% of the numbers of all the updates fit in 16 bits; set by the server, never by a device."""
    return float(np.quantile(np.abs(updates), 0.999) / LIMIT)


def quantise(update: np.ndarray, step: float, layout: Layout = CHUNKED) -> list[list[int]]:
    """The update as integers (the rest clipped): one list for the single layout, else chunks of 4,000, the last one padded with zeros."""
    q = np.clip(np.rint(np.asarray(update, dtype=np.float64) / step), -(LIMIT + 1), LIMIT).astype(np.int64)
    if layout.size is not None and len(q) > layout.size:
        raise ValueError(f"the update has {len(q)} numbers, the circuit takes at most {layout.size}")
    width = layout.width
    padded = np.zeros(max(1, -(-len(q) // width)) * width, dtype=np.int64)
    padded[: len(q)] = q
    return [padded[i : i + width].tolist() for i in range(0, len(padded), width)]


def energies(update: np.ndarray, step: float, layout: Layout = CHUNKED) -> list[int]:
    return [int(np.sum(np.asarray(c, dtype=np.int64) ** 2)) for c in quantise(update, step, layout)]


def chunk_bounds(updates: np.ndarray, step: float, energy_ratio: float, layout: Layout = CHUNKED) -> list[int]:
    """Per proof, energy_ratio times the median squared length over the updates: the gate's size rule (a ratio of 4 is its norm
    ratio of 2, squared), for the whole update in the single layout and chunk by chunk otherwise."""
    per_update = np.array([energies(u, step, layout) for u in updates], dtype=np.float64)
    return [int(np.ceil(energy_ratio * float(np.median(per_update[:, j])))) for j in range(per_update.shape[1])]


def _run(job: dict, timeout: float = 900) -> list[dict]:
    with tempfile.TemporaryDirectory() as tmp:
        job["out"] = str(Path(tmp) / "out.json")
        spec = Path(tmp) / "job.json"
        spec.write_text(json.dumps(job))
        done = subprocess.run(["node", "--max-old-space-size=4096", str(TOOL), str(spec)], cwd=ROOT, capture_output=True, text=True, timeout=timeout)
        if done.returncode != 0 or not Path(job["out"]).exists():
            raise RuntimeError(f"zk tool failed: {done.stderr[-500:]}")
        return json.loads(Path(job["out"]).read_text())


def commit(chunks: list[list[int]], layout: Layout = CHUNKED) -> list[str]:
    """The commitment of each chunk, from the update itself."""
    results = _run({"cmd": "commit", "wasm": str(layout.commit_wasm), "items": [{"q": [str(v) for v in c]} for c in chunks]})
    if not all(r["ok"] for r in results):
        raise ValueError("a chunk is outside the range of 16-bit numbers")
    return [r["commitment"] for r in results]


def prove(chunks: list[list[int]], bounds: list[int], layout: Layout = CHUNKED) -> list[dict]:
    """A proof per chunk, or {"ok": False} for a chunk longer than its bound. Only the device that holds the update can do this."""
    return _run({"cmd": "prove", "wasm": str(layout.prove_wasm), "zkey": str(layout.prove_key),
                 "items": [{"q": [str(v) for v in c], "bound2": str(b)} for c, b in zip(chunks, bounds)]})


def verify(proofs: list[dict], layout: Layout = CHUNKED) -> list[bool]:
    """Whether each {"proof", "publicSignals"} checks out against the verification key."""
    if not proofs:
        return []
    results = _run({"cmd": "verify", "vkey": str(layout.verify_key), "items": [{"proof": p["proof"], "publicSignals": p["publicSignals"]} for p in proofs]})
    return [bool(r.get("ok")) for r in results]


def calldata(proof: dict) -> tuple:
    """(a, b, c, public signals) as the verifier contract takes them."""
    result = _run({"cmd": "calldata", "items": [{"proof": proof["proof"], "publicSignals": proof["publicSignals"]}]})[0]
    a, b, c, pub = json.loads("[" + result["calldata"] + "]")
    return [int(x, 16) for x in a], [[int(x, 16) for x in row] for row in b], [int(x, 16) for x in c], [int(x, 16) for x in pub]


class NormProofRegistry:
    """The on-chain verifier: it checks each proof itself and keeps the commitment and bound it was given for."""

    def __init__(self, ledger, layout: Layout = CHUNKED) -> None:
        art = json.loads((ROOT / "blockchain" / "artifacts" / "contracts" / "NormProofRegistry.sol" / "NormProofRegistry.json").read_text())
        verifier = json.loads((ROOT / "blockchain" / "artifacts" / "contracts" / f"{layout.verifier_file}.sol" / f"{layout.verifier_contract}.json").read_text())
        w3, account = ledger.w3, ledger.account
        self.w3, self.account = w3, account
        v = w3.eth.contract(abi=verifier["abi"], bytecode=verifier["bytecode"])
        v_addr = w3.eth.wait_for_transaction_receipt(v.constructor().transact({"from": account})).contractAddress
        factory = w3.eth.contract(abi=art["abi"], bytecode=art["bytecode"])
        receipt = w3.eth.wait_for_transaction_receipt(factory.constructor(v_addr).transact({"from": account}))
        self.address = receipt.contractAddress
        self.contract = w3.eth.contract(address=self.address, abi=art["abi"])
        self.gas = 0

    @classmethod
    def attach(cls, ledger, address: str) -> "NormProofRegistry":
        art = json.loads((ROOT / "blockchain" / "artifacts" / "contracts" / "NormProofRegistry.sol" / "NormProofRegistry.json").read_text())
        self = cls.__new__(cls)
        self.w3, self.account, self.address, self.gas = ledger.w3, ledger.account, address, 0
        self.contract = ledger.w3.eth.contract(address=address, abi=art["abi"])
        return self

    def record(self, round_no: int, client: int, proofs: list[dict]) -> int:
        """Send one device's proofs for a round. The contract refuses the lot if any proof fails. Returns the gas used."""
        parts = [calldata(p) for p in proofs]
        receipt = self.w3.eth.wait_for_transaction_receipt(self.contract.functions.recordProofs(
            round_no, client, [p[0] for p in parts], [p[1] for p in parts], [p[2] for p in parts], [p[3] for p in parts]).transact({"from": self.account}), timeout=120)
        if receipt.status != 1:
            raise RuntimeError("the registry refused the proofs")
        self.gas += receipt.gasUsed
        return receipt.gasUsed

    def read(self, round_no: int, client: int) -> list[tuple[str, int]]:
        """(commitment, bound) of every chunk the registry holds for this device and round."""
        count = self.contract.functions.chunkCount(round_no, client).call()
        return [(str(c), int(b)) for c, b in (self.contract.functions.chunkAt(round_no, client, i).call() for i in range(count))]


def zero_knowledge_field(step: float, bounds: list[int], commitments: list[str], proofs_hash: list[str], proved: bool, layout: Layout = CHUNKED) -> dict:
    field = {"step": step, "chunks": [{"commitment": c, "bound2": str(b), "proof": h} for c, b, h in zip(commitments, bounds, proofs_hash)], "proved": proved}
    if layout is not CHUNKED:
        field["layout"] = layout.name   # absent means chunks, so records made before the single layout existed hash as they did
    return field


__all__ = ["available", "choose_step", "quantise", "energies", "chunk_bounds", "commit", "prove", "verify", "calldata", "NormProofRegistry", "zero_knowledge_field", "CHUNK", "K", "Layout", "CHUNKED", "SINGLE", "LAYOUTS", "UPDATE_SIZE"]
