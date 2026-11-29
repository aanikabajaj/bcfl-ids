"""Signed live updates and the re-check of live rounds (live/audit.py)."""
import json
import os
import shutil
import socket
import subprocess
import time
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from bcfl_ae.detect import client_error_stats
from bcfl_ids import config as C
from bcfl_ae.federated import ae_config
from bcfl_ae.model import Autoencoder, initial_weights
from bcfl_ids.ledger import InMemoryLedger
from bcfl_ids.model import load_flat
from bcfl_ids.scaler import Scale
from bcfl_ids.signing import DeviceKey
from bcfl_ids.storage import UpdateStore, cid_from_hash
from live.audit import RunAudit, recheck_live, verify_run
from live.chainqueue import BatchedChainLedger
from live.edge import ClientUpdate, EdgeAgent
from live.federation import Coordinator, ModelRegistry
from live.scoring import ModelBundle

NAMES = [f"f{i}" for i in range(115)]


def _bundle():
    return ModelBundle(initial_weights(0).numpy(), np.zeros(115, np.float32), np.ones(115, np.float32), 1.0, 5, {}, list(NAMES))


def _reports(coord, candidate, devices, keys, domain):
    """Each device's error statistics of the candidate, signed, as LiveFederation collects them."""
    rows = np.random.default_rng(1).normal(0, 1, (200, 115)).astype(np.float32)
    model = Autoencoder()
    load_flat(model, candidate.clone())
    model.eval()
    out = []
    for d in devices:
        report = client_error_stats(model, Scale(coord.bundle.mean, coord.bundle.std), rows * (1 + 0.01 * d))
        out.append((d, report, EdgeAgent.sign_report(SimpleNamespace(device=d, key=keys[d]), report, domain, coord.round_no)))
    return out


def _run(tmp_path, rounds=3, flipped=(4,), unsigned=(), ledger=None, retention=None):
    """`rounds` federated rounds of five devices; `flipped` send reversed updates, `unsigned` sign with another key."""
    bundle = _bundle()
    keys = {d: DeviceKey() for d in range(1, 6)}
    coord = Coordinator(bundle, ModelRegistry(tmp_path / "registry"), ae_config(defence="proposed"), ledger=ledger if ledger is not None else InMemoryLedger())
    coord.retention_min = retention
    coord.attach_audit(RunAudit(UpdateStore(tmp_path / "store"), {d: k.address for d, k in keys.items()}))
    g = torch.Generator().manual_seed(0)
    for _ in range(rounds):
        base = torch.randn(coord.w.numel(), generator=g) * 0.001
        updates = []
        for d, key in keys.items():
            u = ClientUpdate(d, base + torch.randn(coord.w.numel(), generator=g) * 0.0001, 100)
            if d in flipped:
                u.delta = -3 * u.delta
            signer = DeviceKey() if d in unsigned else key
            EdgeAgent.sign_update(SimpleNamespace(device=d, key=signer), u, coord.audit.domain, coord.round_no + 1)
            updates.append(u)
        candidate = coord.begin_round(updates)
        reports = _reports(coord, candidate, [u.device for u in updates if u.device not in unsigned], keys, coord.audit.domain)
        coord.finish_round(coord.check_reports(reports))
    return bundle, coord, keys

def _check(bundle, coord, entries=None, addresses=None, manifest=None):
    published = {m["round"]: m["model_hash"] for m in coord.ledger.models}
    return recheck_live(manifest or coord.audit.manifest(), entries or coord.ledger.entries, published.get, coord.audit.store, addresses or coord.audit.addresses, bundle)


def test_an_honest_run_rechecks_clean(tmp_path):
    bundle, coord, _ = _run(tmp_path)
    result = _check(bundle, coord)
    assert result["valid"] and result["rounds_checked"] == 3 and result["votes_checked"] == 3 and result["decisions_differ"] == 0, result["problems"]
    assert all(len(r["reports"]) == 5 and r["threshold"] for r in coord.audit.rounds)
    assert any(not e["accepted"] for e in coord.ledger.entries)  # the reversed update was rejected, and that replays too


def test_an_unsigned_update_never_reaches_the_gate(tmp_path):
    bundle, coord, _ = _run(tmp_path, unsigned=(2,))
    assert not [e for e in coord.ledger.entries if e["client"] == 2]
    assert [x["client"] for x in coord.audit.refused] == [2, 2, 2]
    result = _check(bundle, coord)
    assert result["valid"] and result["refused_updates"] == 3, result["problems"]


def test_a_changed_verdict_a_foreign_key_and_a_missing_file_are_caught(tmp_path):
    bundle, coord, keys = _run(tmp_path)
    forged = [dict(e) for e in coord.ledger.entries]
    forged[0]["score"] = 3
    result = _check(bundle, coord, entries=forged)
    assert not result["valid"] and result["decisions_differ"] >= 1

    other = {**coord.audit.addresses, 3: DeviceKey().address}  # what device 3 published is not what signed
    result = _check(bundle, coord, addresses=other)
    assert not result["valid"] and {p["client"] for p in result["problems"]} == {3}

    (coord.audit.store.local_dir / cid_from_hash(coord.ledger.entries[1]["update_hash"])).unlink()
    result = _check(bundle, coord)
    assert not result["valid"] and any("missing" in p["problem"] for p in result["problems"])


def test_another_starting_model_is_noticed(tmp_path):
    bundle, coord, _ = _run(tmp_path, rounds=1)
    other = ModelBundle(initial_weights(1).numpy(), bundle.mean, bundle.std, 1.0, 5, {}, list(NAMES))
    assert not _check(other, coord)["valid"]


def test_a_run_without_any_round_says_so(tmp_path):
    bundle = _bundle()
    audit = RunAudit(UpdateStore(tmp_path / "store"), {})
    result = recheck_live(audit.manifest(), [], {}.get, audit.store, {}, bundle)
    assert not result["valid"] and result["rounds_checked"] == 0 and result["problems"][0]["problem"] == "no round to re-check"


def test_a_changed_threshold_a_dropped_report_and_a_changed_report_are_caught(tmp_path):
    bundle, coord, _ = _run(tmp_path, rounds=2)
    manifest = coord.audit.manifest()

    def changed(edit):
        copy = json.loads(json.dumps(manifest))
        edit(copy["rounds"][0])
        return _check(bundle, coord, manifest=copy)

    result = changed(lambda r: r.update(threshold=r["threshold"] * 1.5))
    assert not result["valid"] and any("threshold" in p["problem"] for p in result["problems"])
    result = changed(lambda r: r["reports"][0]["report"]["q"].update({k: 9.0 for k in r["reports"][0]["report"]["q"]}))
    assert not result["valid"] and any("not signed" in p["problem"] for p in result["problems"])
    result = changed(lambda r: r.update(reports=[]))
    assert not result["valid"] and any("do not lead to publishing" in p["problem"] for p in result["problems"])


def test_an_unsigned_report_does_not_vote(tmp_path):
    bundle, coord, keys = _run(tmp_path, rounds=1)
    assert coord.check_reports([(1, {"n": 1}, None)]) == []
    assert coord.audit.refused[-1]["client"] == 1


NODE = C.BLOCKCHAIN_DIR / "node_modules"


@pytest.fixture(scope="module")
def chain_node():
    if not NODE.exists() or not shutil.which("npx"):
        pytest.skip("blockchain tools not installed")
    env = {**os.environ, "HARDHAT_DISABLE_TELEMETRY_PROMPT": "true"}
    proc = subprocess.Popen([shutil.which("npx"), "hardhat", "node", "--hostname", "127.0.0.1", "--port", "8598"], cwd=C.BLOCKCHAIN_DIR, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, env=env)
    deadline = time.time() + 60
    while time.time() < deadline:
        with socket.socket() as s:
            s.settimeout(0.3)
            if s.connect_ex(("127.0.0.1", 8598)) == 0:
                break
        time.sleep(0.3)
    else:
        proc.kill()
        pytest.fail("Hardhat node did not start")
    yield "http://127.0.0.1:8598"
    if os.name == "nt":
        subprocess.run(["taskkill", "/PID", str(proc.pid), "/T", "/F"], capture_output=True)
    else:
        proc.terminate()
    proc.wait(timeout=10)


def test_the_batched_contract_checks_signatures_and_the_run_rechecks_from_it(chain_node, tmp_path):
    ledger = BatchedChainLedger(chain_node, tmp_path / "outbox")
    try:
        bundle, coord, keys = _run(tmp_path, rounds=2, ledger=ledger)
        assert ledger.flush(60) and coord.audit.domain == ledger.address
        assert len(ledger.entries) == 10
        result = verify_run(coord, {"bundle": bundle, "folder": tmp_path})
        assert result["valid"] and result["ledger_read_from"] == "the chain", result["problems"]

        # the contract itself refuses an unsigned or wrongly signed row for a signing device
        functions, account = ledger.contract.functions, ledger.w3.eth.accounts[0]
        with pytest.raises(Exception):
            functions.commitRound(9, b"\x00" * 32, [9], [1], [90], [b"\x11" * 32], [b"\x22" * 32]).transact({"from": account})
        with pytest.raises(Exception):
            functions.commitSignedRound(9, b"\x00" * 32, [(9, 1, 90, b"\x11" * 32, b"\x22" * 32, b"\x01" * 65)]).transact({"from": account})
    finally:
        ledger.close()
