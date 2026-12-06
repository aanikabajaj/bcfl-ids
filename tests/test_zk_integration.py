"""Size proofs inside the federation: devices prove, the server verifies and records, an outsider re-checks (bcfl_ids/zk.py,
distributed/zkphase.py). Skipped unless the zero-knowledge tools are built (zk/scripts/build.ps1)."""
import copy
import json

import numpy as np
import pytest

from bcfl_ids import zk
from bcfl_ids.chain import audit
from bcfl_ids.ledger import canonical_hash
from bcfl_ids.storage import UpdateStore, cid_from_hash

pytestmark = pytest.mark.skipif(not zk.available(), reason="zero-knowledge tools not built")


def test_quantising_pads_and_clips_and_the_bounds_follow_the_median():
    update = np.zeros(4500)
    update[0], update[-1] = 100.0, -100.0
    chunks = zk.quantise(update, step=1.0)
    assert [len(c) for c in chunks] == [4000, 4000] and chunks[0][0] == 100 and chunks[1][499] == -100 and chunks[1][500:] == [0] * 3500
    clipped = zk.quantise(np.array([1e9, -1e9]), step=1.0)[0]
    assert clipped[:2] == [32767, -32768]
    rows = np.stack([np.full(4000, 1.0), np.full(4000, 2.0), np.full(4000, 3.0)])
    assert zk.chunk_bounds(rows, step=1.0, energy_ratio=4.0) == [4 * 4000 * 4]  # four times the median squared length


def test_a_proof_verifies_carries_the_commitment_of_the_update_and_refuses_a_longer_one():
    update = np.random.default_rng(1).normal(0, 0.003, 4000)
    step = zk.choose_step(update[None, :])
    chunks = zk.quantise(update, step)
    energy = zk.energies(update, step)[0]
    proof = zk.prove(chunks, [energy * 2])[0]
    assert proof["ok"] and zk.verify([proof]) == [True]
    assert proof["publicSignals"] == [zk.commit(chunks)[0], str(energy * 2)]  # the commitment the server recomputes from the update
    assert zk.prove(chunks, [energy // 2])[0]["ok"] is False                  # a bound the update exceeds cannot be proved
    forged = {"proof": proof["proof"], "publicSignals": [proof["publicSignals"][0], str(energy * 6)]}
    assert zk.verify([forged]) == [False]


def test_the_zk_field_is_hashed_into_a_record_only_when_present():
    record = {"round": 1, "client": 2, "cosine": 0.5, "norm_ratio": 1.0, "score": 80, "gate_passed": True, "on_probation": False, "included": True,
              "reason": "ok", "update_hash": "0x" + "ab" * 32}
    with_zk = {**record, "zk": {"proved": True, "step": 1.0, "chunks": []}}
    plain = canonical_hash(record)
    entries = [{"round": 1, "client": 2, "score": 80, "record_hash": plain}]
    assert audit([record], entries)["valid"]
    assert not audit([with_zk], entries)["valid"]  # the field changes the hash, so it cannot be added afterwards


def test_a_federated_run_proves_updates_and_an_outsider_catches_tampering(tmp_path):
    from distributed.run import audit_run, audit_zk, launch

    arrays = {}
    rng = np.random.default_rng(3)
    for d in range(1, 10):  # nine devices with small synthetic data; the model is the real detector
        arrays |= {f"x_train_{d}": rng.normal(size=(60, 115)).astype(np.float32), f"y_train_{d}": rng.integers(0, 11, 60).astype(np.uint8),
                   f"x_test_{d}": rng.normal(size=(20, 115)).astype(np.float32), f"y_test_{d}": rng.integers(0, 11, 20).astype(np.uint8)}
    data = tmp_path / "devices.npz"
    np.savez(data, **arrays)
    outcome = launch(tmp_path / "run", data, rounds=1, batch_size=32, attack="sign_flip", attackers=(1,), misbehave={2: "bad-proof"}, zk=True, timeout=900)
    z = outcome["records"]
    status = {r["client"]: r["zk"]["proved"] for r in z}
    assert not status[1] and not status[2], "the sign-flip attacker and the device claiming another bound must not be proved"
    assert all(v for d, v in status.items() if d not in (1, 2)), status
    checked = audit_run(tmp_path / "run", outcome)
    assert checked["valid"] and checked["zk"]["updates_proved"] == 7 and checked["zk"]["chunks_verified"] == 7 * len(next(r for r in z if r["zk"]["proved"])["zk"]["chunks"])

    store = UpdateStore(tmp_path / "run" / "store")
    proved = next(r for r in z if r["zk"]["proved"])
    # a record that names another commitment than the proof carries
    changed = copy.deepcopy(outcome)
    target = next(r for r in changed["records"] if r["client"] == proved["client"])
    target["zk"]["chunks"][0]["commitment"] = "12345"
    assert any("not for the commitment" in p["problem"] for p in audit_zk(tmp_path / "run", changed, store, None)["problems"])
    # a record that points at another device's proof
    other = next(r for r in changed["records"] if r["zk"]["proved"] and r["client"] != proved["client"])
    target["zk"]["chunks"][0] = copy.deepcopy(other["zk"]["chunks"][0])
    assert audit_zk(tmp_path / "run", changed, store, None)["problems"]
    # a proof file that is not what its hash says is refused by the store
    path = tmp_path / "run" / "store" / cid_from_hash(proved["zk"]["chunks"][0]["proof"])
    path.write_bytes(json.dumps({"proof": {}, "publicSignals": []}).encode())
    with pytest.raises(Exception):
        audit_zk(tmp_path / "run", outcome, store, None)
