"""vary_batch: a different installation of the same device (more or fewer packets, other packet sizes)."""
import numpy as np

from live import lab
from live.sources import vary_batch


def batch(n=4000):
    t = np.sort(np.random.default_rng(0).uniform(0, 100, n))
    return lab.Batch(t, np.full(n, 100), 6, 1, 2, 40000, 443)


def test_rate_above_one_adds_copies_and_below_one_thins_and_time_stays_sorted():
    b = batch()
    up = vary_batch(b, np.random.default_rng(1), rate=2.5)
    down = vary_batch(batch(), np.random.default_rng(1), rate=0.4)
    assert 2.3 * 4000 < len(up) < 2.7 * 4000 and 0.35 * 4000 < len(down) < 0.45 * 4000
    assert (np.diff(up.t) >= 0).all() and (np.diff(down.t) >= 0).all()


def test_size_factor_scales_and_clips():
    out = vary_batch(batch(100), np.random.default_rng(2), size=20.0)
    assert out.size.max() == 1500 and out.size.min() >= 40
    assert (vary_batch(batch(100), np.random.default_rng(2), size=0.1).size == 40).all()


def test_identity_leaves_the_batch_alone():
    b = batch(500)
    assert len(vary_batch(b, np.random.default_rng(3))) == 500
