"""Signed live updates and the re-check of live rounds (live/audit.py)."""
import numpy as np
import torch

from bcfl_ae.federated import ae_config
from bcfl_ae.model import initial_weights
from bcfl_ids.ledger import InMemoryLedger
from bcfl_ids.signing import DeviceKey
from bcfl_ids.storage import UpdateStore, cid_from_hash
from live.audit import RunAudit, recheck_live
from live.edge import ClientUpdate
from live.federation import Coordinator, ModelRegistry
from live.scoring import ModelBundle

NAMES = [f"f{i}" for i in range(115)]


def _bundle():
    return ModelBundle(initial_weights(0).numpy(), np.zeros(115, np.float32), np.ones(115, np.float32), 1.0, 5, {}, list(NAMES))


def _stats():
    return [{"n": 100, "mean": 0.1, "m2": 0.0, "quantile": 0.2, "q": 0.2, "count": 100}]


def _run(tmp_path, rounds=3, flipped=(4,), unsigned=()):
    """`rounds` federated rounds of five devices; `flipped` send reversed updates, `unsigned` sign with another key."""
    bundle = _bundle()
    keys = {d: DeviceKey() for d in range(1, 6)}
    coord = Coordinator(bundle, ModelRegistry(tmp_path / "registry"), ae_config(defence="proposed"), ledger=InMemoryLedger())
    coord.audit = RunAudit(UpdateStore(tmp_path / "store"), {d: k.address for d, k in keys.items()})
    g = torch.Generator().manual_seed(0)
    for _ in range(rounds):
        base = torch.randn(coord.w.numel(), generator=g) * 0.001
        updates = []
        for d, key in keys.items():
            u = ClientUpdate(d, base + torch.randn(coord.w.numel(), generator=g) * 0.0001, 100)
            if d in flipped:
                u.delta = -3 * u.delta
            signer = DeviceKey() if d in unsigned else key
            agent = type("A", (), {"device": d, "key": signer})()
            from live.edge import EdgeAgent

            EdgeAgent.sign_update(agent, u, coord.audit.domain, coord.round_no + 1)
            updates.append(u)
        candidate = coord.begin_round(updates)
        coord.w = candidate  # publish the candidate, as finish_round does after the threshold vote
        coord.ledger.anchor_model(coord.round_no, __import__("bcfl_ids.simulator").simulator.weights_hash(candidate))
        coord.audit.model_published(coord.round_no, candidate)
    return bundle, coord, keys


def _check(bundle, coord, entries=None, addresses=None, manifest=None):
    published = {m["round"]: m["model_hash"] for m in coord.ledger.models}
    return recheck_live(manifest or coord.audit.manifest(), entries or coord.ledger.entries, published.get, coord.audit.store, addresses or coord.audit.addresses, bundle)


def test_an_honest_run_rechecks_clean(tmp_path):
    bundle, coord, _ = _run(tmp_path)
    result = _check(bundle, coord)
    assert result["valid"] and result["rounds_checked"] == 3 and result["decisions_differ"] == 0, result["problems"]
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
