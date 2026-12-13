"""The zero-knowledge step of a round, from the server's side (bcfl_ids/zk.py).

After the updates are in, the server announces a rounding step and a size bound per proof (one for the whole update in the single
layout, one per chunk of 4,000 numbers otherwise). Each device proves, from the update it sent, that it fits. The server verifies the proofs, recomputes the commitment of every chunk from the update it
received (so a proof is tied to that very update), and records the commitments and bounds with the proofs' hashes. With a registry
contract, the proofs are also checked on chain.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from bcfl_ids import zk
from bcfl_ids.ledger import sha256_hex

from . import wire


def proof_bytes(proof: dict) -> bytes:
    return json.dumps({"proof": proof["proof"], "publicSignals": proof["publicSignals"]}, sort_keys=True, separators=(",", ":")).encode()


def receive(links: dict, d: int, round_no: int, count: int, keys=None, lie_about=()) -> tuple[list | None, dict | None]:
    """One device's proofs for the round: (the proofs, or None; the signed submission, or None). With `keys` = (domain, addresses), a
    submission not signed by the device is refused. `lie_about` is for tests only: the server claims that those devices sent nothing."""
    if d not in links:
        return None, None
    try:
        header, _ = wire.recv(links[d])
    except (wire.Closed, TypeError):
        links.pop(d).close()
        return None, None
    return check(header, d, round_no, count, keys, lie_about)


def check(header: dict, d: int, round_no: int, count: int, keys=None, lie_about=()) -> tuple[list | None, dict | None]:
    """What a device answered, as `receive` returns it, whatever carried the answer."""
    if header.get("type") != "zkproof" or header.get("round") != round_no or not isinstance(header.get("proofs"), list) or len(header["proofs"]) != count:
        return None, None
    if d in lie_about:
        return None, None
    submission = None
    if keys is not None:
        from bcfl_ids.signing import KIND_PROOF, signed_by

        domain, addresses = keys
        try:
            signature = bytes.fromhex(header.get("signature", ""))
            if not signed_by(addresses[d], signature, domain, KIND_PROOF, round_no, d, zk.submission_hash(header["proofs"])):
                return None, None
        except (ValueError, KeyError, TypeError):
            return None, None
        submission = {"hash": zk.submission_hash(header["proofs"]), "signature": signature.hex()}
    return header["proofs"], submission


def announce_to(links: dict, present: list[int], announce: dict, payload: bytes = b"", relayed: bool = False) -> None:
    """Send the round's bounds to every device. `relayed`: the link of a device is its fog node's, so each message says whom it is for
    and how many answers the fog node is to bring back."""
    expect = [d for d in present if d in links]
    for d in expect:
        try:
            wire.send(links[d], {**announce, "to": d, "expect": expect} if relayed else announce, payload)
        except (wire.Closed, KeyError):
            gone = links.pop(d, None)
            if gone:
                gone.close()


def _collect(links, present, announce, payload, round_no, count, keys, lie_about, relayed, exchange):
    """Announce the round's bounds and take the answers: over the devices' sockets, or through `exchange(present, announce, payload)`,
    which returns {device: its answer} for another transport (the live system, Flower)."""
    if exchange is None:
        announce_to(links, present, announce, payload, relayed)
        answers = {d: receive(links, d, round_no, count, keys, lie_about) for d in present}
    else:
        told = exchange(present, announce, payload)
        answers = {d: check(told.get(d) or {}, d, round_no, count, keys, lie_about) for d in present}
    return {d: a[0] for d, a in answers.items()}, {d: a[1] for d, a in answers.items()}


def answer(update: np.ndarray, announce: dict, payload: bytes, key, domain: str, device: int, prover: str = "snarkjs") -> dict:
    """A device's side without sockets: prove its own update against what was announced, and sign what it hands in."""
    from bcfl_ids.signing import KIND_PROOF

    layout = zk.LAYOUTS[announce.get("layout") or announce["mode"]]
    chunks = zk.quantise(update, float(announce["step"]), layout)
    if layout.aligned:
        m = np.frombuffer(payload, dtype=np.int16).reshape(int(announce["chunks"]), zk.CHUNK).astype(np.int64).tolist()
        results = zk.prove_align(chunks, m, layout, prover)
    else:
        results = zk.prove(chunks, [int(b) for b in announce["bounds"]], layout, prover)
    round_no = int(announce["round"])
    signature = key.sign(domain, KIND_PROOF, round_no, device, zk.submission_hash(results))
    return {"type": "zkproof", "device": device, "round": round_no, "proofs": results, "signature": signature.hex()}


def keep_update(folder, device: int, round_no: int, digest: str, signature: bytes) -> None:
    """A device's own signed note of an update it sends, in the layout `distributed.run.audit_sent` reads."""
    out = Path(folder) / "updates"
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{round_no}_{device}.json").write_text(json.dumps({"device": device, "round": round_no, "hash": digest, "signature": signature.hex()}))


def keep_proofs(folder, reply: dict) -> None:
    """A device's own copy of the proofs it hands in (what `answer` returned), as `distributed.run.audit_published` reads it."""
    out = Path(folder) / "proofs"
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{reply['round']}_{reply['device']}.json").write_text(json.dumps({k: reply[k] for k in ("device", "round", "proofs", "signature")}))


def clear_copies(folder) -> None:
    """Remove the copies of an earlier run kept in the same place."""
    for kind in ("updates", "proofs"):
        for old in (Path(folder) / kind).glob("*.json"):
            old.unlink()


class RoundProofs:
    """The zero-knowledge step for a coordinator that is not the socket server: one call per round, with what the audit needs kept."""

    def __init__(self, mode: str, enforce: str, store, ratio: float, cos_min: float, registry=None, prover: str = "snarkjs", slots: int = 2) -> None:
        if mode not in zk.LAYOUTS or enforce not in zk.ENFORCE_MODES:
            raise ValueError(f"unknown zero-knowledge mode {mode!r} or enforcement {enforce!r}")
        if not zk.available(zk.LAYOUTS[mode]):
            raise RuntimeError("the zero-knowledge tools are not built (zk/scripts/build.ps1)")
        if prover == "native" and not zk.native_available():
            raise RuntimeError("the native prover is not available (tools/rapidsnark and a running Docker)")
        self.layout, self.enforce, self.store, self.ratio, self.cos_min = zk.LAYOUTS[mode], enforce, store, ratio, cos_min
        self.registry, self.prover, self.slots = registry, prover, max(1, slots)
        self.rounds: list[dict] = []

    def round(self, round_no: int, devices: list[int], rows: np.ndarray, keys, ask) -> dict[int, dict]:
        """`ask(device, announce, payload)` returns that device's answer (see `answer`). A device that fails to answer is unproven."""
        from concurrent.futures import ThreadPoolExecutor

        def one(d, announce, payload):
            try:
                return ask(d, announce, payload)
            except Exception as exc:  # a device that cannot prove must not stop the round
                print(f"round {round_no}: device {d} gave no proof: {type(exc).__name__}: {exc}", flush=True)
                return None

        def exchange(present, announce, payload):
            announce = {**announce, "mode": self.layout.name, "prover": self.prover}
            with ThreadPoolExecutor(max_workers=self.slots) as pool:
                answers = {d: pool.submit(one, d, announce, payload) for d in present}
            return {d: f.result() for d, f in answers.items()}

        if self.layout.aligned:
            fields, totals = run_align({}, devices, rows, round_no, self.ratio, self.cos_min, self.store, self.registry, keys, exchange=exchange)
        else:
            fields, totals = run({}, devices, rows, round_no, self.ratio, self.store, self.registry, self.layout, keys, exchange=exchange)
        self.rounds.append({"round": round_no, **totals})
        return fields

    def summary(self) -> dict:
        """The "zk" part of a run's outcome, as the audit reads it."""
        return {"rounds": self.rounds, "registry": self.registry.address if self.registry else None, "gas": self.registry.gas if self.registry else 0,
                "layout": self.layout.name, "enforce": self.enforce, "keys": zk.key_id(self.layout.verify_key), "receipts": None}


def chain_registry(rpc: str, mode: str):
    """A verifier contract on a local chain, and what an auditor needs to read it again."""
    ledger = chain_account(rpc)
    return (zk.AlignRegistry if zk.LAYOUTS[mode].aligned else zk.NormProofRegistry)(ledger, zk.LAYOUTS[mode])


def chain_account(rpc: str):
    from types import SimpleNamespace

    from web3 import Web3

    from bcfl_ids.chain_wallet import ensure_signing

    w3 = Web3(Web3.HTTPProvider(rpc))
    w3, address = ensure_signing(w3)
    return SimpleNamespace(w3=w3, account=address)


def run(links: dict, present: list[int], updates: np.ndarray, round_no: int, ratio: float, store, registry=None, layout: zk.Layout = zk.CHUNKED, keys=None, lie_about=(), relayed: bool = False, exchange=None) -> tuple[dict[int, dict], dict]:
    """`updates` has one row per present device, in the order of `present`. Returns the "zk" field of every device's record and totals."""
    step = zk.choose_step(updates)
    bounds = zk.chunk_bounds(updates, step, ratio, layout)
    announce = {"type": "zkbounds", "round": round_no, "step": step, "bounds": [str(b) for b in bounds]}
    received, submissions = _collect(links, present, announce, b"", round_no, len(bounds), keys, lie_about, relayed, exchange)

    flat = [(d, j, p) for d, proofs in received.items() if proofs for j, p in enumerate(proofs) if p.get("ok") and "proof" in p and "publicSignals" in p]
    verdicts = dict(zip([(d, j) for d, j, _ in flat], zk.verify([p for _, _, p in flat], layout))) if flat else {}
    chunks = {d: zk.quantise(updates[present.index(d)], step, layout) for d in received if received[d]}
    owed = [(d, j) for d in chunks for j in range(len(bounds))]
    commitments = dict(zip(owed, zk.commit([chunks[d][j] for d, j in owed], layout))) if owed else {}

    fields: dict[int, dict] = {}
    proved_total = 0
    for d in present:
        proofs = received[d]
        if not proofs:
            fields[d] = {"proved": False, "reason": "no proofs arrived", "step": step}
            continue
        good = [bool(proofs[j].get("ok")) and verdicts.get((d, j), False)
                and [str(x) for x in proofs[j]["publicSignals"]] == [commitments[(d, j)], str(bounds[j])] for j in range(len(bounds))]
        if not all(good):
            cause = "the device could not prove its update within the bounds" if not all(p.get("ok") for p in proofs) else "a proof did not check out against the update and the bounds"
            fields[d] = {"proved": False, "reason": cause, "step": step}
            continue
        hashes = []
        for p in proofs:
            data = proof_bytes(p)
            store.put(data)
            hashes.append(sha256_hex(data))
        fields[d] = zk.zero_knowledge_field(step, bounds, [commitments[(d, j)] for j in range(len(bounds))], hashes, True, layout)
        proved_total += 1
        if registry is not None:
            registry.record(round_no, d, proofs)
    for d in present:
        if submissions[d]:
            fields[d]["submission"] = submissions[d]   # the device's signature over what it handed in, whether or not it checked out
    return fields, {"step": step, "bounds": bounds, "devices_proved": proved_total, "devices_present": len(present)}


def cosine_fraction(cos_min: float) -> tuple[int, int]:
    """The gate's cosine threshold as a fraction, so the contract can compare with integers (0.1 is 1/10)."""
    from fractions import Fraction

    fraction = Fraction(cos_min).limit_denominator(1000)
    return fraction.numerator, fraction.denominator


def run_align(links: dict, present: list[int], updates: np.ndarray, round_no: int, ratio: float, cos_min: float, store, registry=None, keys=None, lie_about=(), relayed: bool = False, exchange=None) -> tuple[dict[int, dict], dict]:
    """The aligned layout (norm_align.circom): the proofs show what each device's update is, against the round's reference (the
    coordinate median of the updates, as the gate uses). Size and direction are then decided from the public numbers with integers, by
    the server and, with a registry, by the contract. A device that fails a rule can still prove; it cannot hide that it fails."""
    layout = zk.ALIGN
    step = zk.choose_step(updates)
    ref_chunks = zk.quantise(zk.reference(updates), step, layout)
    ref_commits = zk.commit(ref_chunks, layout)
    bound = zk.align_bound(updates, step, ratio)
    cos_num, cos_den = cosine_fraction(cos_min)
    if registry is not None:
        registry.set_reference(round_no, ref_commits, bound, cos_num, cos_den)
    announce = {"type": "zkbounds", "round": round_no, "step": step, "layout": layout.name, "bound": str(bound), "cos": [cos_num, cos_den], "chunks": len(ref_chunks)}
    payload = np.asarray(ref_chunks, dtype=np.int16).tobytes()
    received, submissions = _collect(links, present, announce, payload, round_no, len(ref_chunks), keys, lie_about, relayed, exchange)

    flat = [(d, j, p) for d, proofs in received.items() if proofs for j, p in enumerate(proofs) if isinstance(p, dict) and p.get("ok") and "proof" in p and "publicSignals" in p]
    verdicts = dict(zip([(d, j) for d, j, _ in flat], zk.verify([p for _, _, p in flat], layout))) if flat else {}
    q_chunks = {d: zk.quantise(updates[present.index(d)], step, layout) for d in received if received[d]}
    owed = [(d, j) for d in q_chunks for j in range(len(ref_chunks))]
    commitments = dict(zip(owed, zk.commit([q_chunks[d][j] for d, j in owed], layout))) if owed else {}
    expected = {d: zk.align_numbers(q_chunks[d], ref_chunks) for d in q_chunks}

    fields: dict[int, dict] = {}
    proved_total = within_total = 0
    for d in present:
        proofs = received[d]
        if not proofs:
            fields[d] = {"proved": False, "reason": "no proofs arrived", "step": step, "layout": layout.name}
            continue
        good = True
        for j in range(len(ref_chunks)):
            p = proofs[j]
            if not (isinstance(p, dict) and p.get("ok") and verdicts.get((d, j), False)):
                good = False
                break
            seen = zk.decode_align(p["publicSignals"])
            want = (commitments[(d, j)], ref_commits[j], expected[d]["energy"][j], expected[d]["ref_energy"][j], expected[d]["dot"][j])
            if (seen["commitment"], seen["ref_commitment"], seen["energy"], seen["ref_energy"], seen["dot"]) != (want[0], want[1], want[2], want[3], want[4]):
                good = False
                break
        if not good:
            fields[d] = {"proved": False, "reason": "a proof did not check out against the update and the reference", "step": step, "layout": layout.name}
            continue
        hashes = []
        for p in proofs:
            data = proof_bytes(p)
            store.put(data)
            hashes.append(sha256_hex(data))
        numbers = expected[d]
        energy, ref_energy, dot = sum(numbers["energy"]), sum(numbers["ref_energy"]), sum(numbers["dot"])
        size_ok, direction_ok = zk.align_verdict(energy, ref_energy, dot, bound, cos_num, cos_den)
        fields[d] = {"layout": layout.name, "proved": True, "step": step, "bound2": str(bound), "cos": [cos_num, cos_den], "energy": energy, "ref_energy": ref_energy,
                     "dot": dot, "size_ok": size_ok, "direction_ok": direction_ok,
                     "chunks": [{"commitment": commitments[(d, j)], "ref_commitment": ref_commits[j], "proof": hashes[j]} for j in range(len(ref_chunks))]}
        proved_total += 1
        within_total += int(size_ok and direction_ok)
        if registry is not None:
            registry.record(round_no, d, proofs)
    for d in present:
        if submissions[d]:
            fields[d]["submission"] = submissions[d]
    return fields, {"step": step, "bound": bound, "cos": [cos_num, cos_den], "ratio": ratio, "devices_proved": proved_total, "devices_within": within_total,
                    "devices_present": len(present), "reference": ref_commits}