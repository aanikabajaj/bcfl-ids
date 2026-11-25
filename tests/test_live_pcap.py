"""Packet files in, 115 features out. Skipped when scapy is not installed (requirements-live.txt)."""
import numpy as np
import pytest

pytest.importorskip("scapy")

from live.extractor import NAMES, FeatureExtractor
from live.pcapio import generate, read_pcap


def col(name):
    return NAMES.index(name)


def test_pcap_roundtrip_and_attack_features(tmp_path):
    path = tmp_path / "lab.pcap"
    log = generate(path, [("benign", 5), ("syn_flood", 2), ("benign", 3)], seed=1)
    assert [s["kind"] for s in log] == ["benign", "syn_flood", "benign"]
    packets = list(read_pcap(path))
    assert len(packets) > 800  # about 5 pps benign for 8 s plus about 400 pps flood for 2 s
    assert all(b.t >= a.t for a, b in zip(packets, packets[1:]))
    feats = FeatureExtractor().process(packets)
    assert feats.shape == (len(packets), 115) and np.isfinite(feats).all()
    times = np.array([p.t for p in packets])
    quiet = feats[(times < log[0]["end"])][-1]
    flood = feats[(times >= log[1]["start"]) & (times < log[1]["end"])][-1]
    assert flood[col("HH_L1_weight")] > 20 * quiet[col("HH_L1_weight")]   # the flood is visible in the window features
    assert flood[col("HH_jit_L1_mean")] < quiet[col("HH_jit_L1_mean")]    # and packets arrive much closer together


def test_generator_is_repeatable(tmp_path):
    a, b = tmp_path / "a.pcap", tmp_path / "b.pcap"
    generate(a, [("benign", 2), ("scan", 1)], seed=7)
    generate(b, [("benign", 2), ("scan", 1)], seed=7)
    assert a.read_bytes() == b.read_bytes()
