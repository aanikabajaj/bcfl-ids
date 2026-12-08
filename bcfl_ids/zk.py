"""Zero-knowledge proofs that a device's update is within a size limit (docs/ZK_FEASIBILITY.md), through Circom and snarkjs.

The update is rounded to 16-bit integers with a step the server announces and proved to have squared length at most a bound. Two
layouts: SINGLE, one proof for the whole update (the detector's 23,819 numbers), and CHUNKED, proofs of 4,000 numbers each (the last
padded with zeros), which need a much smaller key. Each proof carries a Poseidon commitment to what it covers, which whoever holds the
update can recompute (`commit`). Optional: needs the compiler's output in zk/build (zk/scripts/build.ps1).
"""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import tempfile
from dataclasses import dataclass, replace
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
ROUNDING_ROOM = 1.02   # the bound is taken in rounded integers, so an update right at the gate's limit is not refused for the rounding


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
    aligned: bool = False     # the circuit also takes a reference and reports squared lengths and a dot product (norm_align.circom)

    @property
    def width(self) -> int:
        return self.size or CHUNK


CHUNKED = Layout("chunks", None, BUILD / "n4000" / "main_js" / "main.wasm", BUILD / "n4000" / "key.zkey", BUILD / "n4000" / "vkey.json",
                 BUILD / "commit4000" / "commit_only_js" / "commit_only.wasm", "NormVerifier", "Groth16Verifier")
SINGLE = Layout("single", UPDATE_SIZE, BUILD / f"n{UPDATE_SIZE}" / "main_js" / "main.wasm", BUILD / f"n{UPDATE_SIZE}" / "key.zkey",
                BUILD / f"n{UPDATE_SIZE}" / "vkey.json", BUILD / f"commit{UPDATE_SIZE}" / "commit_only_js" / "commit_only.wasm",
                "SingleNormVerifier", "SingleNormVerifier")
ALIGN = Layout("align", None, BUILD / "align4000" / "main_js" / "main.wasm", BUILD / "align4000" / "key.zkey", BUILD / "align4000" / "vkey.json",
              BUILD / "commit4000" / "commit_only_js" / "commit_only.wasm", "AlignVerifier", "AlignNormVerifier", aligned=True)
LAYOUTS = {CHUNKED.name: CHUNKED, SINGLE.name: SINGLE, ALIGN.name: ALIGN}


KEYS = ZK_DIR / "keys"   # verification keys kept so that saved runs stay checkable after a rebuild: keys/<set>/<layout>.json


def key_id(path: Path) -> str:
    """Names a verification key by its content, whatever the file's layout on disk."""
    return hashlib.sha256(json.dumps(json.loads(path.read_text()), sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def audit_layout(layout: Layout, wanted: str | None, allow_test_keys: bool = False) -> tuple[Layout, str, str]:
    """(the layout with the verification key to check a saved run with, the key set's name, a problem or ""). `wanted` is the key id the
    run recorded; None for a run made before runs recorded it, which used the test keys. The old test keys are only used when the caller
    allows it: whoever made them could forge proofs, so a server must not be able to choose them for itself."""
    if wanted is None and not allow_test_keys:
        return layout, "current", ""
    candidates = [("test", KEYS / "test" / f"{layout.name}.json"), *((d.name, d / f"{layout.name}.json") for d in sorted(KEYS.glob("*")) if d.name != "test"), ("current", layout.verify_key)]
    for name, path in candidates:
        if path.exists() and (name == "test" if wanted is None else key_id(path) == wanted):
            if name == "test" and not allow_test_keys:
                return layout, "test", "the run's proofs were made with the old single-contributor test keys, which are only accepted when asked for"
            return replace(layout, verify_key=path), name, ""
    return layout, "current", "the verification key this run names is not among the kept keys"


def available(layout: Layout = CHUNKED) -> bool:
    return all(p.exists() for p in (layout.prove_wasm, layout.prove_key, layout.verify_key, layout.commit_wasm, TOOL, ZK_DIR / "node_modules" / "snarkjs"))

def choose_step(updates: np.ndarray) -> float:
    """A step so that 99.9% of the numbers of all the updates fit in 16 bits; set by the server, never by a device."""
    return float(np.quantile(np.abs(updates), 0.999) / LIMIT)


def quantise(update: np.ndarray, step: float, layout: Layout = CHUNKED) -> list[list[int]]:
    """The update as integers (the rest clipped): one list for the single layout, else chunks of 4,000, the last one padded with zeros."""
    q = np.clip(np.rint(np.asarray(update, dtype=np.float64) / step), -(LIMIT + 1), LIMIT).astype(np.int64)
    if layout.size is not None and len(q) > layout.size:
        raise ValueError(f"the update has {len(q)} numbers, the circuit takes at most {layout.size}; the chunks and align layouts take any size")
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
    if layout.size is not None:
        # One proof for the whole update: exactly the gate's rule, the update's length against the median length (not the median of the
        # squares, which differs for an even number of devices), plus a little room for the rounding to integers.
        median_norm = float(np.median(np.sqrt(per_update[:, 0])))
        return [int(np.ceil(energy_ratio * median_norm ** 2 * ROUNDING_ROOM))]
    return [int(np.ceil(energy_ratio * float(np.median(per_update[:, j])))) for j in range(per_update.shape[1])]


def reference(updates: np.ndarray) -> np.ndarray:
    """The gate's reference direction: the coordinate-wise median of the updates (the lower middle one for an even count, as torch does)."""
    rows = np.sort(np.asarray(updates, dtype=np.float64), axis=0)
    return rows[(len(rows) - 1) // 2]


def align_bound(updates: np.ndarray, step: float, energy_ratio: float) -> int:
    """The gate's size rule in integers: energy_ratio (the norm ratio, squared) times the median update's squared length, which is
    the square of the median length (lower middle one for an even count), with a little room for the rounding."""
    norms = np.sort(np.sqrt([sum(energies(u, step, ALIGN)) for u in updates]))
    return int(np.ceil(energy_ratio * float(norms[(len(norms) - 1) // 2]) ** 2 * ROUNDING_ROOM))


def align_numbers(q_chunks: list[list[int]], m_chunks: list[list[int]]) -> dict:
    """What the circuit's public numbers must be, computed directly (the server and an auditor can; the proof lets others check them)."""
    q = np.asarray(q_chunks, dtype=np.int64)
    m = np.asarray(m_chunks, dtype=np.int64)
    return {"energy": [int(x) for x in (q * q).sum(axis=1)], "ref_energy": [int(x) for x in (m * m).sum(axis=1)], "dot": [int(x) for x in (q * m).sum(axis=1)]}


def chunk_offset() -> int:
    return CHUNK * (1 << (2 * K - 2))


def decode_align(public_signals: list) -> dict:
    """The five public numbers of an aligned proof: commitments of the update and of the reference, both squared lengths, the dot product."""
    commit_q, commit_m, energy, ref_energy, shifted = (int(x) for x in public_signals)
    return {"commitment": str(commit_q), "ref_commitment": str(commit_m), "energy": energy, "ref_energy": ref_energy, "dot": shifted - chunk_offset()}


def align_verdict(energy: int, ref_energy: int, dot: int, bound2: int, cos_num: int, cos_den: int) -> tuple[bool, bool]:
    """(size rule met, direction rule met) from the totals, with the same integer arithmetic as AlignProofRegistry."""
    size_ok = energy <= bound2
    direction_ok = dot > 0 and energy > 0 and ref_energy > 0 and cos_den * cos_den * dot * dot >= cos_num * cos_num * energy * ref_energy
    return size_ok, direction_ok


def prove_align(q_chunks: list[list[int]], m_chunks: list[list[int]], layout: Layout = ALIGN, prover: str = "snarkjs") -> list[dict]:
    """A proof per chunk of what the update and the reference are (never refused for a rule, only for numbers outside 16 bits)."""
    return _prove([{"inputs": {"q": [str(v) for v in q], "m": [str(v) for v in m]}} for q, m in zip(q_chunks, m_chunks)], layout, prover)


ENFORCE_MODES = ("off", "proof", "rules")


def admits(mode: str, field: dict | None) -> tuple[bool, str]:
    """Whether an update may be aggregated under an enforcement mode, from the zero-knowledge field of its record, and why not.
    off: always. proof: only with a valid proof (for the size layouts a proof exists only within the bound). rules: also, for the aligned
    layout, only if the numbers in the proof meet the size and the direction rule."""
    if mode == "off":
        return True, ""
    if not field or not field.get("proved"):
        return False, "no valid zero-knowledge proof"
    if mode == "rules":
        broken = [name for name, key in (("size", "size_ok"), ("direction", "direction_ok")) if field.get(key) is False]
        if broken:
            return False, "outside the " + " and ".join(broken) + " rule"
    return True, ""


PROVERS = ("snarkjs", "native")
# The native prover is rapidsnark's Linux build (it has no Windows one), run in a container with no network.
RAPIDSNARK = ROOT / "tools" / "rapidsnark" / "unpacked" / "rapidsnark-linux-x86_64-v0.0.8"


def native_image() -> str:
    return os.environ.get("BCFL_ZK_IMAGE", "bcfl-lab:latest")   # any image with glibc and libstdc++ will do


def native_available() -> bool:
    """The prover is unpacked, Docker is running and the image is there (nothing is downloaded for it)."""
    if not (RAPIDSNARK / "bin" / "prover").exists():
        return False
    try:
        return subprocess.run(["docker", "image", "inspect", native_image()], capture_output=True, timeout=60).returncode == 0
    except (OSError, subprocess.TimeoutExpired):
        return False


def _prove(items: list[dict], layout: Layout, prover: str) -> list[dict]:
    if prover == "snarkjs":
        return _run({"cmd": "prove", "wasm": str(layout.prove_wasm), "zkey": str(layout.prove_key), "items": items})
    if prover != "native":
        raise ValueError(f"unknown prover {prover}")
    return _prove_native(items, layout)


def _prove_native(items: list[dict], layout: Layout, timeout: float = 900) -> list[dict]:
    """Witnesses with Node (which also refuses what breaks the circuit's rules), then all the proofs in one container."""
    with tempfile.TemporaryDirectory() as tmp:
        made = _run({"cmd": "witness", "wasm": str(layout.prove_wasm), "items": [{**item, "wtns": str(Path(tmp) / f"{i}.wtns")} for i, item in enumerate(items)]})
        ready = [i for i, r in enumerate(made) if r["ok"]]
        if ready:
            script = "set -e; for i in " + " ".join(map(str, ready)) + "; do /rs/bin/prover /k/key.zkey /w/$i.wtns /w/$i.proof /w/$i.public >/dev/null; done"
            done = subprocess.run(["docker", "run", "--rm", "--network", "none", "-v", f"{RAPIDSNARK}:/rs:ro", "-v", f"{layout.prove_key}:/k/key.zkey:ro",
                                   "-v", f"{tmp}:/w", "--entrypoint", "sh", native_image(), "-c", script], capture_output=True, text=True, timeout=timeout)
            if done.returncode != 0:
                raise RuntimeError(f"native prover failed: {(done.stderr or done.stdout)[-500:]}")

        def read(path: str):
            return json.loads((Path(tmp) / path).read_text().rstrip("\x00 \r\n"))

        return [{"ok": True, "proof": read(f"{i}.proof"), "publicSignals": read(f"{i}.public")} if r["ok"] else r for i, r in enumerate(made)]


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


def prove(chunks: list[list[int]], bounds: list[int], layout: Layout = CHUNKED, prover: str = "snarkjs") -> list[dict]:
    """A proof per chunk, or {"ok": False} for a chunk longer than its bound. Only the device that holds the update can do this."""
    return _prove([{"q": [str(v) for v in c], "bound2": str(b)} for c, b in zip(chunks, bounds)], layout, prover)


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
        if layout.aligned:
            raise ValueError("use AlignRegistry for the aligned layout")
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


class AlignRegistry:
    """The on-chain verifier of the aligned layout: it checks each proof and decides the size and direction rules from their numbers."""

    def __init__(self, ledger, layout: Layout = ALIGN) -> None:
        art = json.loads((ROOT / "blockchain" / "artifacts" / "contracts" / "AlignProofRegistry.sol" / "AlignProofRegistry.json").read_text())
        verifier = json.loads((ROOT / "blockchain" / "artifacts" / "contracts" / f"{layout.verifier_file}.sol" / f"{layout.verifier_contract}.json").read_text())
        w3, account = ledger.w3, ledger.account
        self.w3, self.account = w3, account
        v = w3.eth.contract(abi=verifier["abi"], bytecode=verifier["bytecode"])
        v_addr = w3.eth.wait_for_transaction_receipt(v.constructor().transact({"from": account})).contractAddress
        factory = w3.eth.contract(abi=art["abi"], bytecode=art["bytecode"])
        receipt = w3.eth.wait_for_transaction_receipt(factory.constructor(v_addr, chunk_offset()).transact({"from": account}))
        self.address = receipt.contractAddress
        self.contract = w3.eth.contract(address=self.address, abi=art["abi"])
        self.gas = 0

    @classmethod
    def attach(cls, ledger, address: str) -> "AlignRegistry":
        art = json.loads((ROOT / "blockchain" / "artifacts" / "contracts" / "AlignProofRegistry.sol" / "AlignProofRegistry.json").read_text())
        self = cls.__new__(cls)
        self.w3, self.account, self.address, self.gas = ledger.w3, ledger.account, address, 0
        self.contract = ledger.w3.eth.contract(address=address, abi=art["abi"])
        return self

    def _send(self, call) -> int:
        receipt = self.w3.eth.wait_for_transaction_receipt(call.transact({"from": self.account}), timeout=120)
        if receipt.status != 1:
            raise RuntimeError("the registry refused the call")
        self.gas += receipt.gasUsed
        return receipt.gasUsed

    def set_reference(self, round_no: int, commitments: list[str], bound2: int, cos_num: int, cos_den: int) -> int:
        return self._send(self.contract.functions.setReference(round_no, [int(c) for c in commitments], int(bound2), cos_num, cos_den))

    def record(self, round_no: int, client: int, proofs: list[dict]) -> int:
        parts = [calldata(p) for p in proofs]
        return self._send(self.contract.functions.recordProofs(round_no, client, [p[0] for p in parts], [p[1] for p in parts], [p[2] for p in parts], [p[3] for p in parts]))

    def reference_of(self, round_no: int) -> dict:
        commitments, bound2, num, den = self.contract.functions.referenceOf(round_no).call()
        return {"commitments": [str(c) for c in commitments], "bound2": int(bound2), "cos": (int(num), int(den))}

    def result_of(self, round_no: int, client: int) -> dict:
        commitments, energy, ref_energy, dot, size_ok, direction_ok, recorded = self.contract.functions.resultOf(round_no, client).call()
        return {"commitments": [str(c) for c in commitments], "energy": int(energy), "ref_energy": int(ref_energy), "dot": int(dot),
                "size_ok": bool(size_ok), "direction_ok": bool(direction_ok), "recorded": bool(recorded)}


def zero_knowledge_field(step: float, bounds: list[int], commitments: list[str], proofs_hash: list[str], proved: bool, layout: Layout = CHUNKED) -> dict:
    field = {"step": step, "chunks": [{"commitment": c, "bound2": str(b), "proof": h} for c, b, h in zip(commitments, bounds, proofs_hash)], "proved": proved}
    if layout is not CHUNKED:
        field["layout"] = layout.name   # absent means chunks, so records made before the single layout existed hash as they did
    return field


def submission_hash(results: list[dict]) -> str:
    """The hash a device signs for the proofs it hands in for one round (with KIND_PROOF), whatever they say, including 'could not prove'."""
    from .ledger import sha256_hex

    return sha256_hex(json.dumps(results, sort_keys=True, separators=(",", ":")).encode())


__all__ = ["submission_hash", "available", "choose_step", "quantise", "energies", "chunk_bounds", "commit", "prove", "verify", "calldata", "NormProofRegistry", "zero_knowledge_field", "CHUNK", "K", "Layout", "CHUNKED", "SINGLE", "LAYOUTS", "UPDATE_SIZE", "ROUNDING_ROOM", "ALIGN", "AlignRegistry", "reference", "align_bound", "align_numbers", "decode_align", "align_verdict", "prove_align", "chunk_offset", "ENFORCE_MODES", "admits"]
