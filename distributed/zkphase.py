"""The zero-knowledge step of a round, from the server's side (bcfl_ids/zk.py).

After the updates are in, the server announces a rounding step and a size bound per proof (one for the whole update in the single
layout, one per chunk of 4,000 numbers otherwise). Each device proves, from the update it sent, that it fits. The server verifies the proofs, recomputes the commitment of every chunk from the update it
received (so a proof is tied to that very update), and records the commitments and bounds with the proofs' hashes. With a registry
contract, the proofs are also checked on chain.
"""
from __future__ import annotations

import json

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


def run(links: dict, present: list[int], updates: np.ndarray, round_no: int, ratio: float, store, registry=None, layout: zk.Layout = zk.CHUNKED, keys=None, lie_about=(), relayed: bool = False) -> tuple[dict[int, dict], dict]:
    """`updates` has one row per present device, in the order of `present`. Returns the "zk" field of every device's record and totals."""
    step = zk.choose_step(updates)
    bounds = zk.chunk_bounds(updates, step, ratio, layout)
    announce = {"type": "zkbounds", "round": round_no, "step": step, "bounds": [str(b) for b in bounds]}
    announce_to(links, present, announce, relayed=relayed)
    received: dict[int, list[dict] | None] = {}
    submissions: dict[int, dict | None] = {}
    for d in present:
        received[d], submissions[d] = receive(links, d, round_no, len(bounds), keys, lie_about)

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


def run_align(links: dict, present: list[int], updates: np.ndarray, round_no: int, ratio: float, cos_min: float, store, registry=None, keys=None, lie_about=(), relayed: bool = False) -> tuple[dict[int, dict], dict]:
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
    announce_to(links, present, announce, payload, relayed)
    received: dict[int, list[dict] | None] = {}
    submissions: dict[int, dict | None] = {}
    for d in present:
        received[d], submissions[d] = receive(links, d, round_no, len(ref_chunks), keys, lie_about)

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