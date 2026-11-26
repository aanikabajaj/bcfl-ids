"""The even sample of confirmed rows used by --rebaseline-spread (live/rebaseline.py, SpreadSample)."""
import numpy as np
import pytest

from bcfl_ids.config import NUM_FEATURES
from live.edge import EdgeAgent
from live.own_model import fit_own
from live.rebaseline import SpreadSample
from live.scoring import ModelBundle
from live.sources import EndlessSource


def fill(sample, n):
    row = np.empty(3, dtype=np.float32)
    for i in range(n):
        row[:] = i                                  # the same buffer every time: the sample must copy
        sample.add(row, (float(i), i, 0))


def test_keeps_everything_below_the_cap_and_grows():
    s = SpreadSample(10000)
    fill(s, 9000)
    rows, meta = s.items()
    assert len(s) == len(rows) == 9000
    assert [m[0] for m in meta] == list(range(9000))
    assert all(r[0] == m[0] for r, m in zip(rows, meta))


def test_over_the_cap_it_spans_the_whole_period_evenly():
    s = SpreadSample(1000, seed=1)
    fill(s, 20000)
    rows, meta = s.items()
    t = np.array([m[0] for m in meta])
    assert len(s) == 1000 and s.seen == 20000
    assert np.all(np.diff(t) > 0)                                   # time order, no row twice
    assert all(r[0] == m[0] for r, m in zip(rows, meta))            # rows and their data stay together
    assert np.all(np.abs(np.histogram(t, bins=4, range=(0, 20000))[0] - 250) < 60)


def test_bad_size():
    with pytest.raises(ValueError):
        SpreadSample(0)


def test_agent_samples_only_confirmed_rows_and_leaves_the_buffer_alone():
    rng = np.random.default_rng(0)
    w, mean, std, thr, meta = fit_own(rng.normal(size=(400, NUM_FEATURES)).astype(np.float32), epochs=1, seed=0, q=0.999)
    bundle = ModelBundle(w, mean, std, 1e9, 2.0, meta, [f"f{i}" for i in range(NUM_FEATURES)])   # nothing alerts

    def run(spread):
        agent = EdgeAgent(2, bundle)
        agent.track_endpoints, agent.spread = True, spread
        src = EndlessSource(2, seed=1, attack_prob=0.0)
        for t in range(1, 61):
            pkts, y = src.pop(float(t * 10))
            if pkts:
                agent.confirm_y, agent.confirm_from = y, 300.0
                agent.process(pkts)
        return agent

    plain, sampled = run(None), run(SpreadSample(50, seed=3))
    assert len(sampled.spread) == 50
    assert min(m[0] for m in sampled.spread.items()[1]) >= 300.0
    assert [m[0] for m in sampled.train_meta] == [m[0] for m in plain.train_meta]
