"""Virtual lab, packet sources, edge agent, live federation and registry."""
import json

import numpy as np
import pytest
import torch

from bcfl_ae.model import initial_weights
from bcfl_ids.config import CLASSES
from live import lab
from live.edge import ClientUpdate, EdgeAgent
from live.extractor import NAMES, FeatureExtractor
from live.federation import Coordinator, ModelRegistry
from live.scoring import ModelBundle
from live.sources import EndlessSource, RecordedSource


def bundle(threshold=1.0, window=5) -> ModelBundle:
    return ModelBundle(initial_weights(0).numpy(), np.zeros(115, dtype=np.float32), np.ones(115, dtype=np.float32), threshold, window, {"description": "test"}, list(NAMES))


def test_recording_is_repeatable_and_schedule_is_sane():
    a, b = lab.record(3, 0), lab.record(3, 0)
    assert len(a.packets) == len(b.packets) and np.array_equal(a.packets.t, b.packets.t)
    assert np.all(np.diff(a.packets.t) >= 0)
    segs = sorted(a.segments, key=lambda s: s.start)
    for x, y in zip(segs, segs[1:]):
        assert y.start >= x.end + lab.COOLDOWN, "attack windows must not overlap their cool-down"
    test_kinds = {s.kind for s in a.segments if a.splits["test"][0] <= s.start < a.splits["test"][1]}
    assert test_kinds == set(CLASSES[1:]), "every family appears in the test window"
    stealth = [s for s in a.segments if s.variant == "stealth"]
    assert len(stealth) == 10 and all(s.intensity <= 0.08 for s in stealth)
    assert max(s.end for s in a.segments) < a.duration


def test_labels_follow_the_schedule():
    rec = lab.record(2, 0)
    y = lab.row_labels(rec, rec.packets.t)
    s = next(s for s in rec.segments if s.variant == "normal")
    inside = (rec.packets.t >= s.start) & (rec.packets.t < s.end)
    assert (y[inside] == CLASSES.index(s.kind)).all()
    cool = (rec.packets.t >= s.end) & (rec.packets.t < s.end + lab.COOLDOWN)
    assert (y[cool] == -1).all() and (y[rec.packets.t < lab.WARMUP] == -1).all()


@pytest.mark.parametrize("kind", lab.ATTACK_KINDS)
def test_every_attack_comes_from_the_device(kind):
    rng = np.random.default_rng(0)
    b = lab.attack(kind, 4, rng, 100.0, 5.0)
    assert len(b) > 5
    assert (b.src == lab.ip_int(lab.device_ip(4))).all()
    assert b.t.min() >= 100.0 and b.t.max() <= 105.0 + 1e-9


def test_attack_rate_scales_with_intensity():
    rng = np.random.default_rng(1)
    full, stealth = lab.attack("mirai_syn", 1, rng, 0.0, 20.0, 1.0), lab.attack("mirai_syn", 1, rng, 0.0, 20.0, 0.05)
    assert len(full) > 10 * len(stealth) > 0


def test_pcap_roundtrip_preserves_packets_and_features(tmp_path):
    pytest.importorskip("scapy")
    from live.pcapio import read_pcap

    rng = np.random.default_rng(2)
    b = lab.Batch.concat([lab.benign(5, 0, 0.0, 20.0), lab.attack("mirai_udp", 5, rng, 10.0, 3.0)])
    path = tmp_path / "lab.pcap"
    assert lab.write_pcap(b, path) == len(b)
    direct = b.to_pkts()
    back = list(read_pcap(path))
    assert len(back) == len(direct)
    for i in list(range(0, len(direct), max(1, len(direct) // 200))):
        p, q = direct[i], back[i]
        assert (p.src_ip, p.dst_ip, p.sport, p.dport) == (q.src_ip, q.dst_ip, q.sport, q.dport)
        assert q.size == p.size and abs(p.t - q.t) < 2e-6
    f1, f2 = FeatureExtractor().process(direct), FeatureExtractor().process(back)
    assert np.allclose(f1, f2, rtol=1e-3, atol=1e-3)


def test_fast_pcap_reader_matches_scapy_and_can_follow_a_growing_file(tmp_path):
    pytest.importorskip("scapy")
    import threading

    from live.pcapio import read_pcap
    from live.pcaptail import read_pcap_fast

    rng = np.random.default_rng(4)
    b = lab.Batch.concat([lab.benign(5, 0, 0.0, 15.0), lab.attack("mirai_syn", 5, rng, 5.0, 2.0), lab.attack("mirai_scan", 5, rng, 8.0, 2.0)])
    path = tmp_path / "a.pcap"
    lab.write_pcap(b, path)
    fast, slow = list(read_pcap_fast(path)), list(read_pcap(path))
    assert len(fast) == len(slow) == len(b)
    for p, q in zip(fast[::7], slow[::7]):
        assert (p.src_ip, p.dst_ip, p.sport, p.dport, p.size, p.src_mac, p.dst_mac) == (q.src_ip, q.dst_ip, q.sport, q.dport, q.size, q.src_mac, q.dst_mac) and abs(p.t - q.t) < 2e-6
    # follow mode: a writer appends records while the reader is already reading
    growing = tmp_path / "g.pcap"
    data = path.read_bytes()
    growing.write_bytes(data[:24])

    def writer():
        with open(growing, "ab") as f:
            for i in range(24, len(data), 4000):
                f.write(data[i:i + 4000]); f.flush()
                time.sleep(0.002)

    import time
    t = threading.Thread(target=writer); t.start()
    followed = list(read_pcap_fast(growing, follow=True, idle_timeout=1.0))
    t.join()
    assert len(followed) == len(b), "a record split across two writes must not be lost or half-read"


def test_recorded_source_matches_labels():
    src = RecordedSource(3, 0, 12000.0, 9600.0, 9700.0)
    pkts, y = src.pop(9650.0)
    assert len(pkts) == len(y) and all(p.t < 9650.0 for p in pkts)
    more, y2 = src.pop(9700.0)
    assert more and src.pop(9800.0)[0] == [] and src.done


def test_endless_source_runs_across_chunks_with_ground_truth():
    src = EndlessSource(3, seed=5, chunk=100.0, attack_prob=1.0)
    total, labels = 0, []
    for t in (50.0, 120.0, 230.0, 310.0):
        pkts, y = src.pop(t)
        assert len(pkts) == len(y)
        assert all(p.t < t for p in pkts)
        total += len(pkts); labels.append(y)
    assert total > 100 and any((y > 0).any() for y in labels)


def test_agent_scores_hot_swaps_and_keeps_only_clean_rows():
    rng = np.random.default_rng(0)
    pkts = lab.benign(2, 0, 0.0, 300.0).to_pkts()
    agent = EdgeAgent(2, bundle(threshold=1e9, window=3), quarantine=1.0)
    res = agent.process(pkts)
    assert len(res["error"]) == len(pkts) and not res["flag"].any() and not res["alert"].any()
    assert agent.counters["kept_for_training"] == len(pkts)       # nothing was flagged, so every row is usable
    v = agent.scorer.version
    assert agent.install(bundle(threshold=0.0, window=3)) == v + 1
    flood = lab.attack("mirai_syn", 2, rng, 301.0, 3.0).to_pkts()
    res = agent.process(flood)
    assert res["flag"].all() and res["alert"][-1]                    # threshold 0: everything is flagged
    assert agent.counters["alerts"] == 1
    kept = agent.counters["kept_for_training"]
    agent.process(lab.benign(2, 1, 305.0, 320.0).to_pkts())
    assert agent.counters["kept_for_training"] == kept, "rows near an alert must not become training data"


def test_agent_update_and_stats_have_the_right_shape():
    from bcfl_ae.federated import ae_config

    agent = EdgeAgent(4, bundle(threshold=1e9), seed=1)
    agent.process(lab.benign(4, 0, 0.0, 120.0).to_pkts())
    assert agent.ready()
    w = initial_weights(0).clone()
    u = agent.make_update(w, ae_config(defence="proposed"), 1)
    assert isinstance(u, ClientUpdate) and u.delta.shape == w.shape and u.n > 100 and torch.isfinite(u.delta).all()
    s = agent.error_stats(w + u.delta)
    assert s["n"] >= 50 and 0 < s["q"]["0.99"]


def test_timed_vote_matches_its_streaming_form_and_forgets_on_quiet_devices():
    from live.scoring import TimedVote, make_vote, timed_vote

    rng = np.random.default_rng(3)
    t = np.sort(rng.uniform(0, 60, 400))
    flags = rng.random(400) < 0.5
    streaming = TimedVote(30, 2.0, 5).push_many(t, flags)
    assert np.array_equal(streaming, timed_vote(t, flags, 30, 2.0, 5))
    # a flood of 200 flagged rows in 1 s, then one sparse normal row every 5 s: the alert must be off 2 s after the flood ends
    times = np.r_[np.linspace(0, 1, 200), 6.0, 11.0, 16.0]
    f = np.r_[np.ones(200, bool), False, False, False]
    out = timed_vote(times, f, 80, 2.0, 20)
    assert out[150] and not out[-3:].any()
    assert type(make_vote(bundle())).__name__ == "RowVote"
    timed = ModelBundle(bundle().weights, bundle().mean, bundle().std, 1.0, 80, {"params": {"vote_seconds": 2.0, "min_rows": 20}}, list(NAMES))
    assert type(make_vote(timed)).__name__ == "TimedVote"


def test_registry_publishes_atomically_and_loads_back(tmp_path):
    reg = ModelRegistry(tmp_path / "reg")
    assert reg.latest() is None
    b = bundle(threshold=0.7)
    assert reg.publish(b, {"round": 1}) == 1 and reg.publish(b, {"round": 2}) == 2
    assert reg.latest() == 2 and [h["version"] for h in reg.history()] == [1, 2]
    back = reg.load(1)
    assert np.allclose(back.weights, b.weights) and back.threshold == pytest.approx(0.7) and back.features == b.features
    assert not list((tmp_path / "reg").glob(".tmp_*")), "no half-written version directory is left behind"


def test_coordinator_gates_a_poisoned_update_and_publishes(tmp_path):
    torch.manual_seed(0)
    reg = ModelRegistry(tmp_path / "reg")
    coord = Coordinator(bundle(), reg)
    base = torch.randn(initial_weights(0).numel()) * 0.01
    updates = [ClientUpdate(d, base + torch.randn_like(base) * 0.002, 1000) for d in range(1, 9)]
    updates.append(ClientUpdate(9, -base * 50, 1000))              # reversed and amplified, like sign_flip / scaling
    cand = coord.begin_round(updates)
    assert cand is not None
    stats = [{"mean": 0.2, "std": 0.1, "q": {"0.95": 0.4, "0.99": 0.6, "0.995": 0.7, "0.999": 0.9}, "n": 100} for _ in range(8)]
    rec = coord.finish_round(stats)
    assert rec["version"] == 2 and reg.latest() == 2                # version 1 is the initial model
    assert rec["threshold"] == pytest.approx(0.6)
    bad = next(r for r in rec["records"] if r["client"] == 9)
    assert not bad["gate_passed"] and not bad["included"]
    assert json.loads((tmp_path / "reg" / "v2" / "meta.json").read_text())["rejected"] == [9]


def test_round_with_no_participants_is_skipped(tmp_path):
    coord = Coordinator(bundle(), ModelRegistry(tmp_path / "reg"))
    coord.begin_round([ClientUpdate(1, torch.zeros(initial_weights(0).numel()), 10)])
    rec = coord.finish_round([])   # no agent reported statistics: the round must not publish a model
    assert rec["version"] is None and coord.registry.latest() == 1
