"""The proof steps at update sizes other than the detector's: the server's step with real proofs and the real contracts, then the
outsider audit. No training is involved: the updates are random numbers of the wanted length."""
from __future__ import annotations

import copy
import shutil
import subprocess

import numpy as np
import pytest

from bcfl_ids import zk
from bcfl_ids.ledger import sha256_hex
from bcfl_ids.storage import UpdateStore
from distributed import wire, zkphase
from distributed.run import audit_align, audit_zk

from test_zk_integration import node  # noqa: F401  (a local chain)

needs_tools = pytest.mark.skipif(not (zk.available(zk.CHUNKED) and zk.available(zk.ALIGN)), reason="the zero-knowledge tools are not built")


def _round(tmp_path, monkeypatch, layout, size, chain_url):
    """Three devices that prove what the server announces, through zkphase with its messages passed in memory."""
    from bcfl_ids.chain import ChainLedger

    rng = np.random.default_rng(size)
    updates = (rng.normal(0, 0.003, (3, size)) + rng.normal(0, 0.003, size)).astype(np.float32)
    present, asked = [1, 2, 3], {}

    def send(link, header, payload=b""):
        asked[link] = (header, payload)

    def recv(link):
        header, payload = asked[link]
        q = zk.quantise(updates[link - 1], header["step"], layout)
        if layout.aligned:
            ref = np.frombuffer(payload, dtype=np.int16).reshape(header["chunks"], zk.CHUNK).astype(np.int64).tolist()
            proofs = zk.prove_align(q, ref, layout)
        else:
            proofs = zk.prove(q, [int(b) for b in header["bounds"]], layout)
        return {"type": "zkproof", "device": link, "round": 1, "proofs": proofs}, b""

    monkeypatch.setattr(wire, "send", send)
    monkeypatch.setattr(wire, "recv", recv)
    ledger = ChainLedger(chain_url)
    store = UpdateStore(tmp_path / "store")
    registry = (zk.AlignRegistry if layout.aligned else zk.NormProofRegistry)(ledger, layout)
    links = {d: d for d in present}
    if layout.aligned:
        fields, totals = zkphase.run_align(links, present, updates, 1, 4.0, 0.1, store, registry)
    else:
        fields, totals = zkphase.run(links, present, updates, 1, 4.0, store, registry, layout)
    records = []
    for i, d in enumerate(present):
        data = updates[i].tobytes()
        store.put(data)
        records.append({"round": 1, "client": d, "update_hash": sha256_hex(data), "zk": fields[d]})
    outcome = {"records": records, "zk": {"layout": layout.name, "rounds": [{"round": 1, **totals}], "registry": registry.address, "gas": registry.gas}}
    return outcome, store, ledger


@needs_tools
@pytest.mark.parametrize("layout,size", [(zk.CHUNKED, 1500), (zk.CHUNKED, 9000), (zk.ALIGN, 1500), (zk.ALIGN, 9000)], ids=lambda v: getattr(v, "name", v))
def test_the_chunked_proofs_work_at_other_update_sizes_and_every_chunk_must_be_proved(tmp_path, monkeypatch, node, layout, size):  # noqa: F811
    outcome, store, ledger = _round(tmp_path, monkeypatch, layout, size, node)
    chunks = -(-size // zk.CHUNK)
    assert all(r["zk"]["proved"] and len(r["zk"]["chunks"]) == chunks for r in outcome["records"])
    audit = audit_align if layout.aligned else (lambda o, s, led: audit_zk(tmp_path, o, s, led))
    checked = audit(outcome, store, ledger)
    assert not checked["problems"] and checked["chunks_verified"] == 3 * chunks, checked["problems"]
    if chunks > 1:   # a server that records proofs for only part of an update is caught, with or without the chain
        short = copy.deepcopy(outcome)
        short["records"][0]["zk"]["chunks"].pop()
        for led in (ledger, None):
            assert any("the record proves 2 chunks of an update that has 3" in p["problem"] for p in audit(short, store, led)["problems"])


def test_a_short_last_chunk_can_refuse_an_update_that_is_within_the_whole_size_rule():
    """The known weakness of the size-only chunk layout at some sizes: each chunk has its own bound. align adds the chunks up."""
    updates = np.full((3, zk.CHUNK + 1), 1.0)
    updates[0, -1] = 5.0   # one number, alone in the last chunk
    bounds = zk.chunk_bounds(updates, 1.0, 4.0)
    assert zk.energies(updates[0], 1.0)[1] > bounds[1]
    assert sum(zk.energies(updates[0], 1.0, zk.ALIGN)) <= zk.align_bound(updates, 1.0, 4.0)
