"""The packet feature extractor: column layout, hand-computed values and speed."""
import json
import math
import time

import numpy as np
import pytest

from bcfl_ids.config import DEMO_DIR
from live.extractor import NAMES, NUM_FEATURES, FeatureExtractor, Pkt


def pkt(t, size, src="10.0.0.1", dst="10.0.0.2", sport=1000, dport=80):
    return Pkt(t, size, "aa:aa", "bb:bb", src, dst, sport, dport)


def col(name):
    return NAMES.index(name)


def test_layout_matches_the_dataset_columns_exactly():
    assert NUM_FEATURES == 115
    assert NAMES == json.loads((DEMO_DIR / "features.json").read_text())


def test_first_packet():
    x = FeatureExtractor().update(pkt(0.0, 100))
    assert x.shape == (115,)
    assert x[col("H_L5_weight")] == pytest.approx(1.0)
    assert x[col("H_L5_mean")] == pytest.approx(100.0)
    assert x[col("H_L5_variance")] == pytest.approx(0.0, abs=1e-6)
    assert x[col("HH_jit_L1_mean")] == 0.0
    assert np.isfinite(x).all()


def test_damped_statistics_by_hand():
    """Two packets one second apart, L = 1, so the old packet counts half: w = 1.5, mean = 250 / 1.5."""
    ex = FeatureExtractor()
    ex.update(pkt(0.0, 100))
    x = ex.update(pkt(1.0, 200))
    assert x[col("H_L1_weight")] == pytest.approx(1.5)
    assert x[col("H_L1_mean")] == pytest.approx(250 / 1.5)
    assert x[col("H_L1_variance")] == pytest.approx(45000 / 1.5 - (250 / 1.5) ** 2)
    assert x[col("HH_jit_L1_mean")] == pytest.approx((0.5 * 0.0 + 1.0) / 1.5)  # jitter 0 then 1.0 s
    assert x[col("H_L0.01_weight")] == pytest.approx(2.0 ** -0.01 + 1.0)       # slow window barely decays


def test_directions_share_one_conversation():
    ex = FeatureExtractor()
    ex.update(pkt(0.0, 100, "A", "B"))
    ex.update(pkt(0.1, 300, "B", "A"))
    x = ex.update(pkt(0.2, 120, "A", "B"))
    assert x[col("HH_L5_weight")] == pytest.approx(1.5)       # A->B saw 2 packets 0.2 s apart; L=5 halves the first
    assert x[col("HH_L5_magnitude")] == pytest.approx(math.hypot(x[col("HH_L5_mean")], 300), rel=0.05)
    assert -1.0001 <= x[col("HH_L5_pcc")] <= 1.0001


def test_flood_raises_weight_and_shrinks_jitter():
    quiet, flood = FeatureExtractor(), FeatureExtractor()
    for i in range(50):
        q = quiet.update(pkt(i * 1.0, 100))
        f = flood.update(pkt(i * 0.001, 100))
    assert f[col("H_L1_weight")] > 10 * q[col("H_L1_weight")]
    assert f[col("HH_jit_L1_mean")] < q[col("HH_jit_L1_mean")]


def test_long_silence_does_not_divide_by_zero():
    ex = FeatureExtractor()
    ex.update(pkt(0.0, 100, "A", "B"))
    ex.update(pkt(0.1, 300, "B", "A"))
    x = ex.update(pkt(5000.0, 120, "A", "B"))   # 2**(-5 * 5000) underflows to 0.0 without the floor
    assert np.isfinite(x).all()
    x = ex.update(pkt(5000.1, 120, "A", "B"))
    assert np.isfinite(x).all()


def test_idle_conversations_are_evicted_so_memory_stays_bounded():
    rng = np.random.default_rng(0)
    ex = FeatureExtractor(idle_seconds=60.0, clean_every=500)
    t = 0.0
    for i in range(6000):                    # a flood with a fresh source port every packet, for 600 s
        t += 0.1
        ex.update(pkt(t, 60, "A", "B", int(rng.integers(1024, 65535)), 80))
    assert len(ex.hphp) < 1500, len(ex.hphp)          # without eviction this would be about 6000
    assert ex.size() < 3000


def test_a_long_flood_is_capped_by_entry_count():
    rng = np.random.default_rng(1)
    ex = FeatureExtractor(idle_seconds=1e9, clean_every=200, max_entries=300)
    t = 0.0
    for i in range(3000):
        t += 0.01
        ex.update(pkt(t, 60, "A", "B", int(rng.integers(1024, 65535)), 80))
    assert len(ex.hphp) <= 500


def test_eviction_does_not_change_features_of_active_conversations():
    a, b = FeatureExtractor(idle_seconds=60.0, clean_every=50), FeatureExtractor(idle_seconds=1e12, clean_every=10**9)
    t = 0.0
    for i in range(2000):
        t += 0.05
        p = pkt(t, 100 + i % 7, "A", "B", 5000 + i % 3, 443)
        assert np.array_equal(a.update(p), b.update(p))


def test_output_is_always_finite_and_fast():
    ex = FeatureExtractor()
    rng = np.random.default_rng(0)
    t = 0.0
    start = time.perf_counter()
    n = 3000
    for i in range(n):
        t += float(rng.exponential(0.01))
        x = ex.update(pkt(t, float(rng.integers(40, 1500)), f"10.0.0.{i % 5}", f"10.0.1.{i % 3}", int(rng.integers(1024, 65000)), 443))
        assert np.isfinite(x).all()
    rate = n / (time.perf_counter() - start)
    assert rate > 1000, f"extractor too slow: {rate:.0f} packets/s"
