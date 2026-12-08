"""Server, fog nodes and devices as separate programs: same results as the in-process simulator, and what happens when one misbehaves."""
import numpy as np
import pytest
import torch

from bcfl_ids import config as C
from bcfl_ids.simulator import run_simulation
from bcfl_ids.storage import UpdateStore
from distributed.run import audit_run, launch


@pytest.fixture()
def data(clients, tmp_path):
    arrays = {}
    for c in clients:
        arrays |= {f"x_train_{c.device}": np.asarray(c.x_train), f"y_train_{c.device}": np.asarray(c.y_train),
                   f"x_test_{c.device}": np.asarray(c.x_test), f"y_test_{c.device}": np.asarray(c.y_test)}
    path = tmp_path / "devices.npz"
    np.savez(path, **arrays)
    return path


@pytest.fixture()
def one_thread():
    before = torch.get_num_threads()
    torch.set_num_threads(1)  # results repeat exactly only with the same number of threads
    yield
    torch.set_num_threads(before)


@pytest.mark.parametrize("defence, attack, attackers", [("proposed", "none", ()), ("fog", "sign_flip", (1, 4, 7)), ("proposed", "label_flip", (2, 5, 8))])
def test_separate_programs_give_the_simulators_records_and_models(clients, data, tmp_path, one_thread, defence, attack, attackers):
    outcome = launch(tmp_path / "run", data, defence, rounds=2, seed=3, batch_size=32, attack=attack, attackers=attackers)
    cfg = C.SimConfig(defence=defence, rounds=2, seed=3, batch_size=32, attack=attack, n_attackers=len(attackers), attacker_ids=list(attackers))
    here = run_simulation(clients, cfg, store=UpdateStore(tmp_path / "sim"), sign=True)
    assert [r["record_hash"] for r in outcome["records"]] == [r["record_hash"] for r in here["records"]]
    assert [m["model_hash"] for m in outcome["ledger"]["models"]] == [h["model_hash"] for h in here["history"]]
    checked = audit_run(tmp_path / "run", outcome)
    assert checked["valid"] and checked["records_match_ledger"] and checked["signatures"] == "enforced", checked["problems"]


@pytest.mark.parametrize("defence", ["proposed", "fog"])
def test_a_device_with_a_wrong_signature_or_that_leaves_is_left_out_and_reported(data, tmp_path, defence):
    outcome = launch(tmp_path / "run", data, defence, rounds=3, batch_size=32, misbehave={2: "bad-signature", 6: "leave-after-1"})
    assert {(x["round"], x["device"]) for x in outcome["left_out"]} == {(1, 2), (2, 2), (3, 2), (2, 6), (3, 6)}
    assert len(outcome["records"]) == 3 * 9 - 5 and not [r for r in outcome["records"] if r["client"] == 2]
    checked = audit_run(tmp_path / "run", outcome)
    assert checked["records_match_ledger"] and not checked["valid"] and checked["signatures"] == "broken"
    assert {(p["round"], p["client"]) for p in checked["problems"]} == {(1, 2), (2, 2), (3, 2), (2, 6), (3, 6)}


def test_an_update_a_fog_node_throws_away_is_told_apart_from_one_never_sent(data, tmp_path):
    outcome = launch(tmp_path / "run", data, "fog", rounds=2, batch_size=32, fog_drop=(2,), misbehave={6: "leave-after-1"})
    assert {(x["round"], x["device"]) for x in outcome["left_out"]} == {(1, 2), (2, 2), (2, 6)}   # the record alone looks the same for both
    checked = audit_run(tmp_path / "run", outcome)
    assert not checked["valid"]
    assert checked["sent"]["dropped"] == [{"round": 1, "client": 2}, {"round": 2, "client": 2}]


def test_an_honest_run_has_a_note_for_every_record_and_none_dropped(data, tmp_path):
    outcome = launch(tmp_path / "run", data, rounds=2, batch_size=32)
    checked = audit_run(tmp_path / "run", outcome)
    assert checked["valid"] and checked["sent"] == {"notes": len(outcome["records"]), "dropped": []}


def test_the_auditor_uses_the_addresses_devices_published_not_the_servers(data, tmp_path):
    outcome = launch(tmp_path / "run", data, rounds=2, batch_size=32)
    outcome["ledger"]["device_keys"]["4"] = "0x" + "12" * 20  # a server that registered a key of its own for device 4
    checked = audit_run(tmp_path / "run", outcome)
    assert not checked["valid"] and any(p["client"] == 4 for p in checked["problems"])


def test_messages_are_never_unpickled_and_oversized_ones_are_refused():
    import socket
    import struct

    from distributed import wire

    a, b = socket.socketpair()
    a.settimeout(5), b.settimeout(5)
    wire.send(a, {"type": "x"}, b"abc")
    assert wire.recv(b) == ({"type": "x"}, b"abc")
    a.sendall(struct.pack(">II", 10, wire.MAX_PAYLOAD + 1))
    with pytest.raises(wire.Closed):
        wire.recv(b)
    a.close(), b.close()
