"""Zero-knowledge proofs in the live system's rounds and over Flower, with real proofs."""
import copy
import json
import subprocess
import sys

import numpy as np
import pytest

from bcfl_ae.federated import ae_config
from bcfl_ae.model import initial_weights
from bcfl_ids import zk
from bcfl_ids.config import ROOT
from live import lab
from live.audit import recheck_live, start_verifying, verify_run
from live.edge import EdgeAgent
from live.extractor import NAMES
from live.federation import Coordinator, LiveFederation, ModelRegistry
from live.scoring import ModelBundle

pytestmark = pytest.mark.skipif(not (zk.available(zk.ALIGN) and zk.available(zk.CHUNKED)), reason="the zero-knowledge tools are not built")


def run_round(tmp_path, mode, enforce, silent=(), chain_rpc="", before=None):
    bundle = ModelBundle(initial_weights(0).numpy(), np.zeros(115, np.float32), np.ones(115, np.float32), 1e9, 80, {}, list(NAMES))
    agents = {d: EdgeAgent(d, bundle, seed=1) for d in (5, 6, 8)}
    for d, agent in agents.items():
        agent.process(lab.benign(d, 0, 0.0, 900.0).to_pkts())
    coord = Coordinator(bundle, ModelRegistry(tmp_path / "registry"), ae_config(defence="proposed", lr=1e-4))
    started = start_verifying(coord, agents, tmp_path, ipfs=False, proofs={"mode": mode, "enforce": enforce, "chain_rpc": chain_rpc})
    for d in silent:
        agents[d].prove_update = lambda *a: None
    if before:
        before(coord, agents)
    rec = LiveFederation(coord, agents, 60.0, 0.0)._round_direct(1)
    return coord, started, rec


def test_a_live_round_is_proved_and_rechecks(tmp_path):
    coord, started, rec = run_round(tmp_path, "align", "proof", silent=(6,))
    by_client = {r["client"]: r for r in rec["records"]}
    assert by_client[5]["zk"]["proved"] and not by_client[6]["zk"]["proved"]
    assert not by_client[6]["included"] and "zero-knowledge" in by_client[6]["reason"]
    result = verify_run(coord, started)
    assert result["valid"], result["problems"]
    assert result["sent"] == {"notes": 3, "dropped": []}
    assert result["zk"]["updates_proved"] == 2 and [u["client"] for u in result["zk"]["unproven"]] == [6]

    # a manifest changed afterwards no longer matches the ledger
    manifest = copy.deepcopy(coord.audit.manifest())
    manifest["rounds"][0]["records"][0]["zk"]["energy"] = 1
    again = recheck_live(manifest, coord.ledger.entries, {m["round"]: m["model_hash"] for m in coord.ledger.models}.get, coord.audit.store, coord.audit.addresses, started["bundle"])
    assert not again["valid"] and any("not the one whose hash is on the ledger" in p["problem"] for p in again["problems"])


def test_the_chunk_layout_with_a_verifier_contract(tmp_path, node):
    coord, started, _ = run_round(tmp_path, "chunks", "proof", chain_rpc=node)
    result = verify_run(coord, started)
    assert result["valid"], result["problems"]
    assert result["zk"]["updates_proved"] == 3 and result["zk"]["registry"] and result["zk"]["registry_gas"] > 0


def test_the_page_is_told_what_each_proof_showed(tmp_path):
    coord, _, _ = run_round(tmp_path, "align", "off", silent=(8,))
    agents = {}
    fed = LiveFederation(coord, agents, 60.0, 1e12)
    fed.future = fed.pool.submit(lambda: {"round": 1, "version": None, "records": coord.history[-1]["records"]})
    fed.future.result()
    proofs = fed.poll(0.0)[0]["proofs"]
    assert proofs["5"]["proved"] and proofs["5"]["size_ok"] is not None and not proofs["8"]["proved"] and proofs["8"]["reason"]


def test_the_live_page_proof_choice():
    from live.lab_engine import LabEngine

    engine = LabEngine()
    assert engine.status()["zk"] == ""
    engine.configure(zk="required")
    assert engine.status()["zk"] == "required"
    with pytest.raises(ValueError):
        engine.configure(zk="sometimes")
    assert engine.status()["zk_prover"] == "snarkjs"
    with pytest.raises(ValueError):
        engine.configure(zk_prover="quantum")


def test_the_faster_prover_is_refused_when_it_cannot_run(monkeypatch):
    from live import lab_engine

    monkeypatch.setattr(lab_engine.zk_tools, "native_available", lambda: False)
    with pytest.raises(ValueError, match="Docker"):
        lab_engine.LabEngine().configure(zk="required", zk_prover="native")
    lab_engine.LabEngine().configure(zk="", zk_prover="native")   # proofs off: the choice of prover does not matter


def test_live_proofs_over_the_flower_bus():
    pytest.importorskip("flwr")
    proc = subprocess.run([sys.executable, "-m", "live.flower_selfcheck", "--verify", "--zk"], capture_output=True, text=True, timeout=900, cwd=str(ROOT))
    line = next((l for l in proc.stdout.splitlines() if l.startswith("RESULT ")), None)
    assert line, proc.stdout[-800:] + proc.stderr[-800:]
    out = json.loads(line[7:])
    assert "error" not in out, out
    assert out["verify"]["valid"], out["verify"]["problems"]
    assert out["verify"]["zk"]["updates_proved"] == 6 and not out["verify"]["zk"]["unproven"]


def test_a_flower_run_with_proofs(tmp_path):
    pytest.importorskip("flwr")
    proc = subprocess.run([sys.executable, "-m", "bcfl_ids.flower_app", "--rounds", "1", "--verify", "--zk", "align", "--zk-enforce", "rules", "--port", "8094", "--run-dir", str(tmp_path)],
                          capture_output=True, text=True, timeout=1500, cwd=str(ROOT))
    text = proc.stdout + proc.stderr[-2000:]
    assert "re-check valid: True | records match the ledger: True" in text, text
    assert "unproven 0" in text, text
    assert "9 updates, 0 not on the ledger" in text, text


def test_a_thrown_away_update_or_proof_is_caught(tmp_path):
    # the server says device 6 sent no proof, although the device did prove and kept its copy, and it loses device 8's update

    def lose_the_proof(agents):
        real = agents[6].prove_update
        agents[6].prove_update = lambda *a: (real(*a), None)[1]

    def lose_the_update(coord):
        real = coord.begin_round
        coord.begin_round = lambda updates, ask=None: real([u for u in updates if u.device != 8], ask)

    coord, started, _ = run_round(tmp_path, "align", "proof", before=lambda c, a: (lose_the_proof(a), lose_the_update(c)))
    result = verify_run(coord, started)
    assert not result["valid"]
    assert result["sent"]["dropped"] == [{"round": 1, "client": 8}]
    assert [d["client"] for d in result["zk"]["published"]["dropped"]] == [6]


def test_a_flower_run_with_a_server_that_drops_an_update(tmp_path):
    pytest.importorskip("flwr")
    proc = subprocess.run([sys.executable, "-m", "bcfl_ids.flower_app", "--rounds", "1", "--verify", "--drop", "4", "--port", "8095", "--run-dir", str(tmp_path)],
                          capture_output=True, text=True, timeout=900, cwd=str(ROOT))
    text = proc.stdout + proc.stderr[-2000:]
    assert "9 updates, 1 not on the ledger" in text and "re-check valid: False" in text, text


from test_zk_integration import node  # noqa: E402,F401  (the local chain fixture)
