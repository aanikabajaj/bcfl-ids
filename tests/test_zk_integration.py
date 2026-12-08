"""Size proofs inside the federation: devices prove, the server verifies and records, an outsider re-checks (bcfl_ids/zk.py,
distributed/zkphase.py). Skipped unless the zero-knowledge tools are built (zk/scripts/build.ps1)."""
import copy
import json
import os
import shutil
import socket
import subprocess
import time

import numpy as np
import pytest
import torch

from bcfl_ids import config as C
from bcfl_ids import zk
from bcfl_ids.config import DEFENCES
from bcfl_ids.chain import audit
from bcfl_ids.ledger import canonical_hash
from bcfl_ids.storage import UpdateStore, cid_from_hash

pytestmark = pytest.mark.skipif(not zk.available(), reason="zero-knowledge tools not built")
single = pytest.mark.skipif(not zk.available(zk.SINGLE), reason="the single-proof circuit is not built (zk/scripts/build.ps1)")
aligned = pytest.mark.skipif(not zk.available(zk.ALIGN), reason="the direction-and-size circuit is not built (zk/scripts/build.ps1)")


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


def test_the_single_layout_covers_the_whole_update_in_one_list():
    short = zk.quantise(np.full(100, 2.0), step=1.0, layout=zk.SINGLE)
    assert len(short) == 1 and len(short[0]) == zk.UPDATE_SIZE and short[0][:100] == [2] * 100 and short[0][100:] == [0] * (zk.UPDATE_SIZE - 100)
    with pytest.raises(ValueError):
        zk.quantise(np.zeros(zk.UPDATE_SIZE + 1), step=1.0, layout=zk.SINGLE)
    rows = np.stack([np.full(zk.UPDATE_SIZE, 1.0), np.full(zk.UPDATE_SIZE, 2.0), np.full(zk.UPDATE_SIZE, 3.0)])
    median_norm_squared = 4 * zk.UPDATE_SIZE   # the median update's squared length (the gate compares lengths with the median length)
    assert zk.chunk_bounds(rows, 1.0, 4.0, zk.SINGLE) == [int(np.ceil(4.0 * median_norm_squared * zk.ROUNDING_ROOM))]
    from bcfl_ids.model import Detector
    assert sum(p.numel() for p in Detector().parameters()) == zk.UPDATE_SIZE, "the circuit was built for another model size"


@single
def test_one_proof_covers_the_whole_update_and_ties_to_its_commitment():
    update = np.random.default_rng(2).normal(0, 0.003, zk.UPDATE_SIZE)
    step = zk.choose_step(update[None, :])
    chunks = zk.quantise(update, step, zk.SINGLE)
    energy = zk.energies(update, step, zk.SINGLE)[0]
    proof = zk.prove(chunks, [energy + 1], zk.SINGLE)[0]
    assert proof["ok"] and zk.verify([proof], zk.SINGLE) == [True]
    assert proof["publicSignals"] == [zk.commit(chunks, zk.SINGLE)[0], str(energy + 1)]
    assert zk.prove(chunks, [energy - 1], zk.SINGLE)[0]["ok"] is False                 # one below the squared length cannot be proved
    assert zk.verify([{"proof": proof["proof"], "publicSignals": [proof["publicSignals"][0], str(energy + 2)]}], zk.SINGLE) == [False]
    assert zk.verify([proof], zk.CHUNKED) == [False]                                    # not a proof under the chunk layout's key


def test_the_zk_field_is_hashed_into_a_record_only_when_present():
    record = {"round": 1, "client": 2, "cosine": 0.5, "norm_ratio": 1.0, "score": 80, "gate_passed": True, "on_probation": False, "included": True,
              "reason": "ok", "update_hash": "0x" + "ab" * 32}
    with_zk = {**record, "zk": {"proved": True, "step": 1.0, "chunks": []}}
    plain = canonical_hash(record)
    entries = [{"round": 1, "client": 2, "score": 80, "record_hash": plain}]
    assert audit([record], entries)["valid"]
    assert not audit([with_zk], entries)["valid"]  # the field changes the hash, so it cannot be added afterwards


@pytest.mark.parametrize("mode", [pytest.param("single", marks=single), "chunks"])
def test_a_federated_run_proves_updates_and_an_outsider_catches_tampering(tmp_path, mode):
    from distributed.run import audit_run, audit_zk, launch

    arrays = {}
    rng = np.random.default_rng(3)
    for d in range(1, 10):  # nine devices with small synthetic data; the model is the real detector
        arrays |= {f"x_train_{d}": rng.normal(size=(60, 115)).astype(np.float32), f"y_train_{d}": rng.integers(0, 11, 60).astype(np.uint8),
                   f"x_test_{d}": rng.normal(size=(20, 115)).astype(np.float32), f"y_test_{d}": rng.integers(0, 11, 20).astype(np.uint8)}
    data = tmp_path / "devices.npz"
    np.savez(data, **arrays)
    outcome = launch(tmp_path / "run", data, rounds=1, batch_size=32, attack="sign_flip", attackers=(1,), misbehave={2: "bad-proof"}, zk=True, zk_mode=mode, timeout=1500)
    z = outcome["records"]
    status = {r["client"]: r["zk"]["proved"] for r in z}
    assert not status[1] and not status[2], "the sign-flip attacker and the device claiming another bound must not be proved"
    assert all(v for d, v in status.items() if d not in (1, 2)), status
    checked = audit_run(tmp_path / "run", outcome)
    assert checked["valid"] and checked["zk"]["updates_proved"] == 7 and checked["zk"]["chunks_verified"] == 7 * len(next(r for r in z if r["zk"]["proved"])["zk"]["chunks"])
    assert len(next(r for r in z if r["zk"]["proved"])["zk"]["chunks"]) == (1 if mode == "single" else 6)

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


@aligned
def test_an_aligned_proof_states_what_the_update_is_and_the_rules_follow_from_it():
    rng = np.random.default_rng(5)
    updates = rng.normal(0, 0.003, (5, 4000))
    updates[:, :200] += 0.004   # a shared direction
    step = zk.choose_step(updates)
    ref = zk.quantise(zk.reference(updates), step, zk.ALIGN)
    q = zk.quantise(updates[0], step, zk.ALIGN)
    proof = zk.prove_align(q, ref)[0]
    assert proof["ok"] and zk.verify([proof], zk.ALIGN) == [True]
    seen = zk.decode_align(proof["publicSignals"])
    numbers = zk.align_numbers(q, ref)
    assert (seen["commitment"], seen["ref_commitment"]) == (zk.commit(q, zk.ALIGN)[0], zk.commit(ref, zk.ALIGN)[0])
    assert (seen["energy"], seen["ref_energy"], seen["dot"]) == (numbers["energy"][0], numbers["ref_energy"][0], numbers["dot"][0])
    bound = zk.align_bound(updates, step, 4.0)
    assert zk.align_verdict(seen["energy"], seen["ref_energy"], seen["dot"], bound, 1, 10) == (True, True)
    flipped = zk.prove_align(zk.quantise(-updates[0], step, zk.ALIGN), ref)[0]   # an update that keeps its size, reversed
    s = zk.decode_align(flipped["publicSignals"])
    assert flipped["ok"] and s["dot"] < 0 and zk.align_verdict(s["energy"], s["ref_energy"], s["dot"], bound, 1, 10) == (True, False)
    forged = {"proof": proof["proof"], "publicSignals": [proof["publicSignals"][0], proof["publicSignals"][1], str(seen["energy"] // 3), proof["publicSignals"][3], proof["publicSignals"][4]]}
    assert zk.verify([forged], zk.ALIGN) == [False]
    assert zk.align_verdict(1, 1, 0, 10, 1, 10) == (True, False) and zk.align_verdict(0, 5, 3, 10, 1, 10) == (True, False)   # no direction without a dot product or a length


@aligned
def test_an_aligned_federated_run_shows_the_attacker_fails_the_rules_and_the_audit_catches_tampering(tmp_path):
    from distributed.run import audit_run, audit_zk, launch

    arrays = {}
    rng = np.random.default_rng(3)
    for d in range(1, 10):
        arrays |= {f"x_train_{d}": rng.normal(size=(60, 115)).astype(np.float32), f"y_train_{d}": rng.integers(0, 11, 60).astype(np.uint8),
                   f"x_test_{d}": rng.normal(size=(20, 115)).astype(np.float32), f"y_test_{d}": rng.integers(0, 11, 20).astype(np.uint8)}
    data = tmp_path / "devices.npz"
    np.savez(data, **arrays)
    outcome = launch(tmp_path / "run", data, rounds=1, batch_size=32, attack="sign_flip", attackers=(1,), misbehave={2: "bad-proof"}, zk=True, zk_mode="align", timeout=1500)
    records = {r["client"]: r for r in outcome["records"]}
    assert not records[2]["zk"]["proved"], "a device that claims another size than it holds must not be proved"
    assert all(r["zk"]["proved"] for d, r in records.items() if d != 2), "every other device can prove what it holds, the attacker too"
    for d, r in records.items():   # the proof's own verdicts follow the gate's: its cosine against the same median, its size against the median size
        if d != 2 and abs(r["cosine"] - 0.1) > 0.03:
            assert r["zk"]["direction_ok"] == (r["cosine"] >= 0.1), (d, r["cosine"], r["zk"]["direction_ok"])
    clear = [d for d, r in records.items() if d != 2 and abs(r["cosine"] - 0.1) > 0.03 and abs(r["norm_ratio"] - 2.0) > 0.05]   # not right at a threshold
    for d in clear:   # both rules together: the proof says the update is within them exactly when the gate lets it through
        assert (records[d]["zk"]["size_ok"] and records[d]["zk"]["direction_ok"]) == records[d]["gate_passed"], (d, records[d]["cosine"], records[d]["norm_ratio"])
    checked = audit_run(tmp_path / "run", outcome)
    outside = {u["client"] for u in checked["zk"]["outside_rules"]}
    assert checked["valid"] and checked["zk"]["updates_proved"] == 8
    assert outside >= {d for d in clear if not records[d]["gate_passed"]} and not (outside & {d for d in clear if records[d]["gate_passed"]})

    store = UpdateStore(tmp_path / "run" / "store")
    changed = copy.deepcopy(outcome)
    target = next(r for r in changed["records"] if r["client"] == 3)
    target["zk"]["energy"] = target["zk"]["energy"] // 2   # a record that claims a smaller size than the update on the ledger has
    assert any("not those of the update" in p["problem"] for p in audit_zk(tmp_path / "run", changed, store, None)["problems"])
    changed = copy.deepcopy(outcome)
    changed["zk"]["rounds"][0]["bound"] = changed["zk"]["rounds"][0]["bound"] * 4   # a bound that is not the gate's rule on the stored updates
    assert any("gate's rule" in p["problem"] for p in audit_zk(tmp_path / "run", changed, store, None)["problems"])


def test_enforcement_modes_decide_from_the_record_alone():
    none, bad = None, {"proved": False, "reason": "x"}
    ok_size = {"proved": True, "step": 1.0, "chunks": []}   # the size layouts: a proof exists only within the bound
    inside = {"proved": True, "size_ok": True, "direction_ok": True}
    wrong_way = {"proved": True, "size_ok": True, "direction_ok": False}
    too_long = {"proved": True, "size_ok": False, "direction_ok": True}
    both = {"proved": True, "size_ok": False, "direction_ok": False}
    for field in (none, bad, ok_size, inside, wrong_way, too_long, both):
        assert zk.admits("off", field) == (True, "")                       # the default changes nothing
    assert [zk.admits("proof", f)[0] for f in (none, bad, ok_size, inside, wrong_way)] == [False, False, True, True, True]
    assert [zk.admits("rules", f)[0] for f in (none, bad, ok_size, inside, wrong_way, too_long, both)] == [False, False, True, True, False, False, False]
    assert zk.admits("rules", both)[1] == "outside the size and direction rule" and zk.admits("rules", wrong_way)[1] == "outside the direction rule"


def test_a_saved_run_is_checked_with_its_own_key_and_the_old_test_keys_only_when_allowed():
    test_key, public_key = zk.KEYS / "test" / "align.json", zk.KEYS / "public" / "align.json"
    assert zk.key_id(test_key) != zk.key_id(public_key)
    layout, name, problem = zk.audit_layout(zk.ALIGN, zk.key_id(public_key))
    assert zk.key_id(layout.verify_key) == zk.key_id(public_key) and name == "public" and not problem
    # a run that names the test key (a server could, to forge proofs) is refused unless the auditor asks for it
    layout, name, problem = zk.audit_layout(zk.ALIGN, zk.key_id(test_key))
    assert layout.verify_key == zk.ALIGN.verify_key and name == "test" and "only accepted when asked for" in problem
    assert zk.audit_layout(zk.ALIGN, zk.key_id(test_key), allow_test_keys=True)[0].verify_key == test_key
    # a run from before keys were named
    assert zk.audit_layout(zk.ALIGN, None)[0].verify_key == zk.ALIGN.verify_key
    assert zk.audit_layout(zk.ALIGN, None, allow_test_keys=True)[0].verify_key == test_key
    assert "not among the kept keys" in zk.audit_layout(zk.ALIGN, "0" * 64)[2]


def _synthetic(tmp_path):
    arrays = {}
    rng = np.random.default_rng(3)
    for d in range(1, 10):
        arrays |= {f"x_train_{d}": rng.normal(size=(60, 115)).astype(np.float32), f"y_train_{d}": rng.integers(0, 11, 60).astype(np.uint8),
                   f"x_test_{d}": rng.normal(size=(20, 115)).astype(np.float32), f"y_test_{d}": rng.integers(0, 11, 20).astype(np.uint8)}
    data = tmp_path / "devices.npz"
    np.savez(data, **arrays)
    return data


def test_a_server_that_claims_a_device_sent_no_proof_is_caught_by_the_devices_own_signed_copy(tmp_path):
    from distributed.run import audit_run, launch

    data = _synthetic(tmp_path)
    outcome = launch(tmp_path / "run", data, rounds=1, batch_size=32, misbehave={2: "bad-proof"}, zk=True, zk_mode="chunks", zk_enforce="proof", zk_lie_about=(3,), timeout=1500)
    records = {r["client"]: r for r in outcome["records"]}
    assert records[3]["zk"]["reason"] == "no proofs arrived" and not records[3]["included"]   # the server's claim, and what it cost device 3
    checked = audit_run(tmp_path / "run", outcome)
    flagged = [p for p in checked["problems"] if "published a signed submission" in p["problem"]]
    assert [p["client"] for p in flagged] == [3] and not checked["valid"]   # device 2 forged its proof, so its own copy does not clear it
    assert checked["zk"]["published"]["valid_but_not_in_record"] == 1
    for d in (1, 4):   # honest devices whose proofs the server recorded: signed submissions are recorded and there is nothing to dispute
        assert records[d]["zk"]["submission"]["signature"]
    # a submission the device did not sign is not counted: swap the signature in device 3's published copy
    path = tmp_path / "run" / "published" / "proofs" / "1_3.json"
    copy_ = json.loads(path.read_text())
    copy_["signature"] = json.loads((tmp_path / "run" / "published" / "proofs" / "1_4.json").read_text())["signature"]
    path.write_text(json.dumps(copy_))
    assert audit_run(tmp_path / "run", outcome)["zk"]["published"]["valid_but_not_in_record"] == 0


@pytest.fixture
def node():
    port = 8597
    npx = shutil.which("npx")
    if not npx or not (C.BLOCKCHAIN_DIR / "node_modules").exists():
        pytest.skip("blockchain tools not installed")
    proc = subprocess.Popen([npx, "hardhat", "node", "--hostname", "127.0.0.1", "--port", str(port)], cwd=C.BLOCKCHAIN_DIR, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                            env={**os.environ, "HARDHAT_DISABLE_TELEMETRY_PROMPT": "true"})
    deadline = time.time() + 60
    while time.time() < deadline:
        with socket.socket() as s:
            s.settimeout(0.3)
            if s.connect_ex(("127.0.0.1", port)) == 0:
                break
        time.sleep(0.3)
    yield f"http://127.0.0.1:{port}"
    subprocess.run(["taskkill", "/PID", str(proc.pid), "/T", "/F"], capture_output=True) if os.name == "nt" else proc.terminate()
    proc.wait(timeout=10)


def test_chain_receipts_tell_a_dropped_proof_from_a_late_one_and_the_round_is_rebuilt(tmp_path, node):
    from bcfl_ids.defences import apply_round
    from bcfl_ids.model import initial_weights
    from bcfl_ids.simulator import weights_hash
    from distributed.run import audit_run, launch

    data = _synthetic(tmp_path)
    outcome = launch(tmp_path / "run", data, rounds=1, batch_size=32, chain=node, misbehave={5: "late-receipt"}, zk=True, zk_mode="chunks", zk_enforce="proof",
                     zk_lie_about=(3,), zk_receipts=True, timeout=1500)
    records = {r["client"]: r for r in outcome["records"]}
    assert not records[3]["included"] and not records[5]["included"]
    checked = audit_run(tmp_path / "run", outcome)
    published = checked["zk"]["published"]
    assert [d["client"] for d in published["dropped"]] == [3] and published["late"] == [{"round": 1, "client": 5, "receipt": "after"}]
    flagged = [p for p in checked["problems"] if "published a signed submission" in p["problem"]]
    assert [p["client"] for p in flagged] == [3] and "before the server recorded the round" in flagged[0]["problem"]
    (rebuilt,) = checked["zk"]["rebuilt"]
    assert rebuilt["restored"] == [3] and rebuilt["largest_weight_change"] > 0
    # the corrected model is the aggregation with device 3 put back and device 5 still out
    store = UpdateStore(tmp_path / "run" / "store")
    stack = torch.stack([torch.from_numpy(np.frombuffer(store.get(cid_from_hash(r["update_hash"])), dtype=np.float32).copy()) for r in outcome["records"]])
    keep = [i for i, r in enumerate(outcome["records"]) if r["included"] or r["client"] == 3]
    config = outcome["config"]
    expected = apply_round(initial_weights(config["seed"]), stack, keep, torch.full((len(stack),), 60.0), DEFENCES["proposed"], config["trim"], config["krum_f"])
    assert weights_hash(expected) == rebuilt["model_hash"]


@aligned
def test_the_proof_rules_alone_keep_the_attacker_out_when_the_server_runs_no_gate(tmp_path):
    from distributed.run import audit_run, launch

    data = _synthetic(tmp_path)
    outcome = launch(tmp_path / "run", data, defence="fedavg", rounds=1, batch_size=32, attack="sign_flip", attackers=(1,), zk=True, zk_mode="align", zk_enforce="rules", timeout=1500)
    records = {r["client"]: r for r in outcome["records"]}
    assert all(r["gate_passed"] for r in records.values())   # no gate: the server's own check refuses nobody
    for d, r in records.items():
        assert r["included"] == (r["zk"]["size_ok"] and r["zk"]["direction_ok"]), d
    assert not all(r["included"] for r in records.values())   # the proofs do leave someone out
    checked = audit_run(tmp_path / "run", outcome)
    assert checked["valid"] and checked["rounds"][0]["model"] == "matches"


@aligned
def test_an_enforced_run_leaves_out_what_the_proofs_do_not_admit_and_the_audit_follows_it(tmp_path):
    from distributed.run import audit_run, launch

    arrays = {}
    rng = np.random.default_rng(3)
    for d in range(1, 10):
        arrays |= {f"x_train_{d}": rng.normal(size=(60, 115)).astype(np.float32), f"y_train_{d}": rng.integers(0, 11, 60).astype(np.uint8),
                   f"x_test_{d}": rng.normal(size=(20, 115)).astype(np.float32), f"y_test_{d}": rng.integers(0, 11, 20).astype(np.uint8)}
    data = tmp_path / "devices.npz"
    np.savez(data, **arrays)
    outcome = launch(tmp_path / "run", data, rounds=1, batch_size=32, attack="sign_flip", attackers=(1,), misbehave={2: "bad-proof"}, zk=True, zk_mode="align", zk_enforce="rules", timeout=1500)
    records = {r["client"]: r for r in outcome["records"]}
    assert not records[2]["included"] and "no valid zero-knowledge proof" in records[2]["reason"]   # the device that forged its size is left out
    for d, r in records.items():
        if d != 2:   # the others are left out exactly when the proved numbers break a rule, or the gate had already refused them
            within = r["zk"]["size_ok"] and r["zk"]["direction_ok"]
            assert r["included"] == (within and r["gate_passed"]), (d, within, r["gate_passed"])
    checked = audit_run(tmp_path / "run", outcome)
    assert checked["valid"] and checked["zk"]["enforce"] == "rules" and (1, 2) in checked["zk"]["excluded"]
    assert checked["rounds"][0]["model"] == "matches"      # the audit rebuilt the aggregation with the same devices left out

    off = copy.deepcopy(outcome)
    off["zk"]["enforce"] = "off"                           # an audit that is not told about the enforcement does not get the recorded model
    assert audit_run(tmp_path / "run", off)["rounds"][0]["model"] == "differs"
    lying = copy.deepcopy(outcome)
    next(r for r in lying["records"] if r["client"] == 2)["included"] = True   # a record that says the unproved device was aggregated
    assert any("aggregated although" in p["problem"] for p in audit_run(tmp_path / "run", lying)["problems"])

@aligned
def test_in_fog_mode_each_group_is_proved_against_its_own_reference_and_checked_on_chain(tmp_path, node):
    from bcfl_ids.config import FOG_GROUPS
    from distributed.run import audit_run, launch

    data = _synthetic(tmp_path)
    outcome = launch(tmp_path / "run", data, defence="fog", rounds=1, batch_size=32, attack="sign_flip", attackers=(4,), chain=node,
                     misbehave={2: "bad-proof"}, zk=True, zk_mode="align", zk_enforce="rules", zk_chain=True, zk_receipts=True, zk_lie_about=(7,), timeout=1500)
    records = {r["client"]: r for r in outcome["records"]}
    assert len(records) == 9 and sorted(outcome["zk"]["registry"]) == sorted(FOG_GROUPS)
    groups = outcome["zk"]["rounds"][0]["groups"]
    assert len({tuple(g["reference"]) for g in groups.values()}) == 3   # three fog nodes, three references
    assert not records[2]["zk"]["proved"] and records[7]["zk"]["reason"] == "no proofs arrived"
    # the reversed update is too long for its own group. Its direction can still pass: among three, its own numbers are part of the median.
    assert not records[4]["zk"]["size_ok"] and not records[4]["included"]
    for d, r in records.items():   # the proof's verdicts are the fog gate's
        if d not in (2, 7):
            assert (r["zk"]["size_ok"] and r["zk"]["direction_ok"]) == r["gate_passed"], d
    checked = audit_run(tmp_path / "run", outcome)
    assert [p["client"] for p in checked["problems"]] == [7], checked["problems"]   # only the proof the server dropped
    assert checked["zk"]["updates_proved"] == 7 and checked["zk"]["published"]["late"] == []
    assert checked["rounds"][0]["model"] == "matches"
    swapped = copy.deepcopy(outcome)   # an audit given another group's contract for a group does not accept it
    swapped["zk"]["registry"]["A"], swapped["zk"]["registry"]["B"] = swapped["zk"]["registry"]["B"], swapped["zk"]["registry"]["A"]
    assert any("registry" in p["problem"] for p in audit_run(tmp_path / "run", swapped)["problems"])


def test_in_fog_mode_the_size_proofs_use_each_groups_own_bound(tmp_path):
    from distributed.run import audit_run, launch

    data = _synthetic(tmp_path)
    outcome = launch(tmp_path / "run", data, defence="fog", rounds=2, batch_size=32, zk=True, zk_mode="chunks", timeout=1500)
    assert all(r["zk"]["proved"] for r in outcome["records"]) and len(outcome["records"]) == 18
    checked = audit_run(tmp_path / "run", outcome)
    assert checked["valid"] and checked["zk"]["updates_proved"] == 18 and checked["zk"]["chunks_verified"] == 108, checked["problems"]


needs_native = pytest.mark.skipif(not (zk.available(zk.CHUNKED) and zk.available(zk.ALIGN) and zk.native_available()), reason="needs the native prover and Docker running")


@needs_native
def test_the_native_prover_states_the_same_things_as_snarkjs_and_refuses_the_same():
    rng = np.random.default_rng(11)
    updates = rng.normal(0, 0.003, (5, 4000))
    step = zk.choose_step(updates)
    q, ref = zk.quantise(updates[0], step, zk.ALIGN), zk.quantise(zk.reference(updates), step, zk.ALIGN)
    (native,), (js,) = zk.prove_align(q, ref, prover="native"), zk.prove_align(q, ref)
    assert native["ok"] and zk.verify([native], zk.ALIGN) == [True] and native["publicSignals"] == js["publicSignals"]
    chunks = zk.quantise(updates[0], step)
    energy = zk.energies(updates[0], step)[0]
    refused, accepted = zk.prove(chunks * 2, [energy - 1, energy], prover="native")   # the first breaks the bound, the second meets it
    assert not refused["ok"] and accepted["ok"] and zk.verify([accepted], zk.CHUNKED) == [True]
