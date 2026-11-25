"""Streaming engine and scorer, on a synthetic model and replay set (no dataset and no artifacts needed)."""
import asyncio
import json

import numpy as np
import pytest
import torch

from bcfl_ae.model import Autoencoder, row_errors
from bcfl_ids.config import CLASSES, DEVICE_IDS, NUM_FEATURES
from bcfl_ids.model import to_flat
from live.scoring import ModelBundle, Scorer, StreamVote
from live.stream import SCENARIOS, Engine, ReplaySource


class Listener:
    def __init__(self):
        self.messages = []

    async def send_text(self, text):
        self.messages.append(json.loads(text))


@pytest.fixture()
def world(tmp_path):
    rng = np.random.default_rng(0)
    torch.manual_seed(0)
    mean, std = np.zeros(NUM_FEATURES), np.ones(NUM_FEATURES)
    model = Autoencoder()
    benign = rng.normal(0, 1, (2000, NUM_FEATURES)).astype(np.float32)
    thr = float(np.quantile(row_errors(model, benign), 0.99))
    names = [f"f{i}" for i in range(NUM_FEATURES)]
    bundle = ModelBundle(to_flat(model).numpy(), mean, std, thr, 5, {"note": "synthetic"}, names)
    arrays = {"devices": np.array(DEVICE_IDS[:2])}
    syn, benign_idx = CLASSES.index("mirai_syn"), CLASSES.index("benign")
    for d in DEVICE_IDS[:2]:
        arrays[f"x_{d}_{benign_idx}"] = rng.normal(0, 1, (500, NUM_FEATURES)).astype(np.float32)
        arrays[f"x_{d}_{syn}"] = rng.normal(7, 1, (500, NUM_FEATURES)).astype(np.float32)
    np.savez(tmp_path / "replay.npz", **arrays)
    return Scorer(bundle), ReplaySource(tmp_path / "replay.npz"), bundle


def test_scorer_version_and_hot_swap(world):
    scorer, _, bundle = world
    assert scorer.version == 1
    x = np.random.default_rng(1).normal(0, 1, (4, NUM_FEATURES)).astype(np.float32)
    before = scorer.errors(x)
    assert scorer.swap(bundle) == 2
    assert np.allclose(before, scorer.errors(x))
    top = scorer.top_features(x[0], k=3)
    assert len(top) == 3 and top[0]["error"] >= top[1]["error"] >= top[2]["error"]


def test_stream_vote_needs_a_majority():
    v = StreamVote(5)
    assert [v.push(f) for f in (True, True, False, False, False)] == [True, True, True, False, False]


def test_engine_detects_the_attack_segment(world, monkeypatch):
    scorer, source, _ = world
    monkeypatch.setitem(SCENARIOS, "t", [("benign", 0.5), ("mirai_syn", 0.5), ("benign", 0.5)])
    engine = Engine(scorer, source)
    listener = Listener()
    engine.listeners.add(listener)
    engine.configure(rate=200, scenario="t", loop=False)

    async def go():
        engine.start()
        await engine.task

    asyncio.run(go())
    kinds = [m["type"] for m in listener.messages]
    assert kinds[0] == "state" and kinds[-1] == "state" and not listener.messages[-1]["running"]
    ticks = [m for m in listener.messages if m["type"] == "tick"]
    assert len(ticks) >= 14
    c = engine.counters
    assert c["tp"] / (c["tp"] + c["fn"]) > 0.7, c
    assert c["fp"] / (c["fp"] + c["tn"]) < 0.1, c
    assert any(m["type"] == "alert" and m["true_family"] == "mirai_syn" and len(m["top_features"]) == 5 for m in listener.messages)
    delays = [m for m in listener.messages if m["type"] == "delay"]
    assert delays and all(0 <= m["seconds"] < 0.5 for m in delays)
    assert engine.status()["latency_ms"]["p99"] > 0
    assert ticks[0]["series"][0]["family"] == "benign" and any(t["segment"]["family"] == "mirai_syn" for t in ticks)


def test_engine_rejects_unknown_scenario(world):
    engine = Engine(world[0], world[1])
    with pytest.raises(ValueError):
        engine.configure(scenario="nope")
