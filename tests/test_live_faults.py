"""Faults the live system must survive: an agent that crashes or hangs, a bus that fails, a poisoned agent. Plus a real Flower round."""
import argparse
import time

import numpy as np
import pytest
import torch

from bcfl_ae.federated import ae_config
from bcfl_ae.model import initial_weights
from live import lab
from live.edge import ClientUpdate, EdgeAgent
from live.extractor import NAMES
from live.federation import Coordinator, LiveFederation, ModelRegistry
from live.poison import PoisonedAgent
from live.scoring import ModelBundle


def bundle(threshold=1.0, window=5) -> ModelBundle:
    return ModelBundle(initial_weights(0).numpy(), np.zeros(115, dtype=np.float32), np.ones(115, dtype=np.float32), threshold, window, {"description": "test"}, list(NAMES))


class Fake:
    """Just enough of an EdgeAgent for the coordinator side."""

    def __init__(self, device, behaviour="ok"):
        self.device, self.behaviour = device, behaviour
        self.installed = 0

    def ready(self):
        return True

    def make_update(self, w, cfg, n):
        if self.behaviour == "crash":
            raise RuntimeError("agent exploded")
        if self.behaviour == "hang":
            time.sleep(5)
        g = torch.Generator().manual_seed(self.device)
        return ClientUpdate(self.device, torch.randn(w.shape, generator=g) * 0.01, 500)

    def error_stats(self, w):
        return {"mean": 0.2, "std": 0.1, "q": {"0.95": 0.4, "0.99": 0.6, "0.995": 0.7, "0.999": 0.9}, "n": 100}

    def install(self, b):
        self.installed += 1
        return 2


def federation(tmp_path, agents, bus=None):
    coord = Coordinator(bundle(), ModelRegistry(tmp_path / "reg"))
    fed = LiveFederation(coord, {a.device: a for a in agents}, 10.0, 0.0, bus=bus)
    fed.agent_timeout = 1.0
    return fed


def finish(fed, t=0.0):
    fed.poll(t)
    deadline = time.time() + 30
    events = []
    while time.time() < deadline:
        events += fed.poll(t)
        if any(e["type"] in ("round", "round_failed") for e in events):
            return events
        time.sleep(0.05)
    raise AssertionError("the round never finished")


def test_a_crashing_agent_is_left_out_and_the_round_still_publishes(tmp_path):
    fed = federation(tmp_path, [Fake(d) for d in range(1, 8)] + [Fake(8, "crash")])
    (ev,) = [e for e in finish(fed) if e["type"] == "round"]
    assert ev["version"] == 2 and ev["participants"] == list(range(1, 8))
    assert ev["failed_agents"][0]["device"] == 8 and "exploded" in ev["failed_agents"][0]["error"]
    assert fed.coord.registry.latest() == 2


def test_a_hung_agent_cannot_stall_the_round(tmp_path):
    fed = federation(tmp_path, [Fake(d) for d in range(1, 8)] + [Fake(8, "hang")])
    t0 = time.time()
    (ev,) = [e for e in finish(fed) if e["type"] == "round"]
    assert time.time() - t0 < 4.5 and ev["version"] == 2 and 8 not in ev["participants"]
    assert "no answer" in ev["failed_agents"][0]["error"]


def test_every_agent_failing_skips_the_round_and_keeps_the_old_model(tmp_path):
    fed = federation(tmp_path, [Fake(1, "crash"), Fake(2, "crash")])
    (ev,) = [e for e in finish(fed) if e["type"] == "round"]
    assert ev["version"] is None and ev["skipped"] and fed.coord.registry.latest() == 1
    assert all(a.installed == 0 for a in fed.agents.values())


class DeadBus:
    def __init__(self):
        self.calls = 0

    def run_round(self, n):
        self.calls += 1
        raise ConnectionError("bus is down")


def test_a_dead_bus_falls_back_to_direct_calls_and_is_not_retried_at_once(tmp_path):
    bus = DeadBus()
    fed = federation(tmp_path, [Fake(d) for d in range(1, 8)], bus=bus)
    (ev,) = [e for e in finish(fed) if e["type"] == "round"]
    assert ev["transport"] == "local-fallback" and "bus is down" in ev["fallback_reason"] and ev["version"] == 2
    fed.next_round = 0.0
    (ev2,) = [e for e in finish(fed, 20.0) if e["type"] == "round"]
    assert ev2["transport"] == "local" and ev2["version"] == 3 and bus.calls == 1   # cooling down: it did not even try


def test_a_bus_that_dies_mid_round_is_not_repeated_locally(tmp_path):
    class HalfBus:
        def __init__(self, fed_ref):
            self.fed_ref = fed_ref

        def run_round(self, n):
            self.fed_ref[0].coord.begin_round([ClientUpdate(1, torch.zeros(initial_weights(0).numel()), 10)])   # work already done
            raise TimeoutError("lost the clients")

    ref = []
    fed = federation(tmp_path, [Fake(d) for d in range(1, 4)], bus=HalfBus(ref))
    ref.append(fed)
    (ev,) = [e for e in finish(fed) if e["type"] == "round"]
    assert ev["transport"] == "flower-failed" and ev["version"] is None
    assert fed.coord.round_no == 1, "the half-finished round must not be run a second time"


def test_a_crashing_agent_is_restarted_by_the_runner():
    from live.lab_run import Run

    a = argparse.Namespace(model=str(__import__("bcfl_ids.config", fromlist=["x"]).ARTIFACTS_DIR / "ae_lab"), split="test", devices=["3"], speed=1.0, tick=0.1, seconds=5.0, hours=0.0, endless=False,
                           federate=False, round_seconds=60.0, registry="", threshold_mode="global", lr=1e-4, seed=0, attack="", attackers=None, chain_rpc="", log="", log_every=60.0, out="")
    run = Run(a)
    first = run.agents[3]

    def boom(pkts):
        raise ValueError("bad packet")

    first.process = boom
    assert run._process(3, [object()]) is None
    assert run.agents[3] is not first and run.agent_restarts == {3: 1}
    assert run._process(3, lab.benign(3, 0, 0.0, 30.0).to_pkts()) is not None      # the new agent works


def rows_for(agent, device, seconds=240.0):
    agent.process(lab.benign(device, 0, 0.0, seconds).to_pkts())


def test_poisoned_updates_have_the_advertised_shape():
    w = initial_weights(0).clone()
    cfg = ae_config(defence="proposed", lr=1e-3)
    honest = EdgeAgent(4, bundle(1e9), seed=1)
    rows_for(honest, 4)
    h = honest.make_update(w, cfg, 1).delta
    for mode, ratio in (("sign_flip", -3.0), ("scaling", 10.0)):
        bad = PoisonedAgent(4, bundle(1e9), mode=mode, seed=1)
        rows_for(bad, 4)
        d = bad.make_update(w, cfg, 1).delta
        assert float(torch.dot(d, h) / (d.norm() * h.norm())) == pytest.approx(np.sign(ratio), abs=0.05)
        assert float(d.norm() / h.norm()) == pytest.approx(abs(ratio), rel=0.05)
    rnd = PoisonedAgent(4, bundle(1e9), mode="random", seed=1)
    rows_for(rnd, 4)
    assert abs(float(torch.dot(rnd.make_update(w, cfg, 1).delta, h)) / (h.norm() ** 2)) < 0.2
    with pytest.raises(ValueError):
        PoisonedAgent(4, bundle(), mode="nope")


def test_evading_agent_trains_on_what_it_was_alerted_about():
    w = initial_weights(0).clone()
    cfg = ae_config(defence="proposed", lr=1e-3)
    evil = PoisonedAgent(4, bundle(1e9), mode="evade", seed=1)
    rows_for(evil, 4)                                              # threshold 1e9: nothing flagged yet, so no suspects
    assert len(evil.suspect_rows) == 0
    honest_like = evil.make_update(w, cfg, 1).delta
    evil.install(bundle(0.0))                                      # now everything is flagged
    rng = np.random.default_rng(0)
    evil.process(lab.attack("mirai_syn", 4, rng, 300.0, 3.0).to_pkts())
    assert len(evil.suspect_rows) > 200
    evil.process(lab.benign(4, 3, 300.0, 520.0).to_pkts())          # keep adding clean rows so both sets are large
    evil.install(bundle(1e9))
    poisoned = evil.make_update(w, cfg, 1).delta
    assert float(torch.nn.functional.cosine_similarity(poisoned, honest_like, dim=0)) < 0.999   # different training data, different update


def test_a_real_flower_round_over_grpc():
    """Two rounds between three agents and the coordinator over gRPC. Run in its own process: Flower's server leaves threads behind."""
    pytest.importorskip("flwr")
    import json
    import subprocess
    import sys

    proc = subprocess.run([sys.executable, "-m", "live.flower_selfcheck"], capture_output=True, text=True, timeout=240, cwd=str(__import__("bcfl_ids.config", fromlist=["x"]).ROOT))
    line = next((l for l in proc.stdout.splitlines() if l.startswith("RESULT ")), None)
    assert line, proc.stdout[-500:] + proc.stderr[-500:]
    out = json.loads(line[7:])
    assert "error" not in out, out
    assert all(out["ready"].values())
    assert [r["version"] for r in out["rounds"]] == [2, 3] and all(r["participants"] == [5, 6, 8] for r in out["rounds"])
    assert out["registry_latest"] == 3
