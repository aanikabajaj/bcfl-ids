"""The dashboard's view of saved proof runs. No proofs are made here: the listing reads saved files."""
from __future__ import annotations

import json

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from backend import zkview


@pytest.fixture
def client(tmp_path, monkeypatch):
    record = {"round": 1, "client": 2, "gate_passed": True, "included": False, "zk": {"proved": False, "reason": "no proofs arrived"}}
    proved = {"round": 1, "client": 4, "gate_passed": False, "included": False, "zk": {"proved": True, "size_ok": False, "direction_ok": True}}
    outcome = {"config": {"defence": "fog", "rounds": 1}, "chain": None, "records": [record, proved], "zk": {"layout": "align", "enforce": "rules", "gas": 0}}
    for name, content in (("with_proofs", outcome), ("without", {**outcome, "zk": None})):
        (tmp_path / name).mkdir()
        (tmp_path / name / "outcome.json").write_text(json.dumps(content))
    (tmp_path / "broken").mkdir()
    (tmp_path / "broken" / "outcome.json").write_text("{")
    monkeypatch.setenv("BCFL_ZK_RUNS", str(tmp_path))
    app = FastAPI()
    app.include_router(zkview.router)
    return TestClient(app)


def test_only_runs_with_proofs_are_listed_and_shown_device_by_device(client):
    assert [r["id"] for r in client.get("/api/zk/runs").json()] == ["with_proofs"]
    first, second = client.get("/api/zk/runs/with_proofs").json()["rows"]
    assert first == {"round": 1, "client": 2, "fog": "A", "gate_passed": True, "included": False, "proved": False, "size_ok": None,
                     "direction_ok": None, "why_not": "no proofs arrived"}
    assert second["proved"] and second["size_ok"] is False and second["fog"] == "B"


def test_a_name_that_was_not_listed_is_refused(client):
    for name in ("without", "broken", "missing", "..", "%2e%2e%5cwith_proofs"):
        assert client.get(f"/api/zk/runs/{name}").status_code == 404, name
    assert client.post("/api/zk/runs/without/audit").status_code == 404


def test_a_run_that_cannot_be_audited_says_so(client):
    response = client.post("/api/zk/runs/with_proofs/audit")
    assert response.status_code == 409 and "could not be audited" in response.json()["detail"]
