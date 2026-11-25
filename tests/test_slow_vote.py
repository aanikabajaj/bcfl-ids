"""The optional second vote for traffic too sparse to reach the model's own vote minimum (docs/SLOW_ATTACKER.md)."""
from pathlib import Path

import numpy as np
import pytest

from bcfl_ids.config import NUM_FEATURES
from live.edge import EdgeAgent
from live.extractor import Pkt
from live.own_model import fit_own
from live.scoring import ModelBundle


def _bundle():
    rng = np.random.default_rng(0)
    w, mean, std, _, meta = fit_own(rng.normal(size=(400, NUM_FEATURES)).astype(np.float32), epochs=1, seed=0, q=0.999)
    meta = {**meta, "params": {"vote_seconds": 2.0, "min_rows": 20}}
    return ModelBundle(w, mean, std, -1.0, 80, meta, [f"f{i}" for i in range(NUM_FEATURES)])   # threshold below zero: every row is flagged


def _alerts(agent, pkts):
    return agent.process(pkts)["alert"]


def test_slow_vote_alerts_on_sparse_flagged_traffic_only_when_set():
    # one packet every 0.2 s for a minute: never more than 10 within 2 s, but 50 within 10 s
    kept = [Pkt(0.2 * i, 200.0, "a", "b", "192.168.50.12", "198.51.100.12", 40000, 443) for i in range(300)]
    bundle = _bundle()
    assert not _alerts(EdgeAgent(2, bundle), kept).any()
    agent = EdgeAgent(2, bundle)
    agent.set_slow_vote(10.0, 20)
    assert _alerts(agent, kept).any()
    agent.install(bundle)
    assert agent.slow_vote is not None      # installing a model does not remove it


def test_slow_vote_rejects_bad_settings():
    agent = EdgeAgent(2, _bundle())
    assert agent.slow_vote is None
    for bad in ((0.0, 20), (10.0, 0)):
        with pytest.raises(ValueError):
            agent.set_slow_vote(*bad)
