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


def run(links: dict, present: list[int], updates: np.ndarray, round_no: int, ratio: float, store, registry=None, layout: zk.Layout = zk.CHUNKED) -> tuple[dict[int, dict], dict]:
    """`updates` has one row per present device, in the order of `present`. Returns the "zk" field of every device's record and totals."""
    step = zk.choose_step(updates)
    bounds = zk.chunk_bounds(updates, step, ratio, layout)
    announce = {"type": "zkbounds", "round": round_no, "step": step, "bounds": [str(b) for b in bounds]}
    for d in present:
        if d in links:
            try:
                wire.send(links[d], announce)
            except wire.Closed:
                links.pop(d).close()
    received: dict[int, list[dict] | None] = {}
    for d in present:
        received[d] = None
        if d not in links:
            continue
        try:
            header, _ = wire.recv(links[d])
            if header.get("type") == "zkproof" and header.get("round") == round_no and isinstance(header.get("proofs"), list) and len(header["proofs"]) == len(bounds):
                received[d] = header["proofs"]
        except (wire.Closed, TypeError):
            links.pop(d).close()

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
    return fields, {"step": step, "bounds": bounds, "devices_proved": proved_total, "devices_present": len(present)}
