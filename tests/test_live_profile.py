"""The endpoint-novelty signal (live/profile.py) and its use inside an edge agent."""
import numpy as np

from bcfl_ae.model import initial_weights
from live.edge import EdgeAgent
from live.extractor import NAMES, Pkt
from live.profile import EndpointProfile, endpoint_keys, novelty_alert, windowed_count
from live.scoring import ModelBundle

ME, CLOUD = "10.0.0.5", "10.0.0.2"


def bundle() -> ModelBundle:
    # a threshold nothing reaches: only the novelty signal can raise an alert here
    return ModelBundle(initial_weights(0).numpy(), np.zeros(115, dtype=np.float32), np.ones(115, dtype=np.float32), 1e9, 5, {"description": "test"}, list(NAMES))


def pkt(t, dst=CLOUD, dport=443, src=ME, sport=40000):
    return Pkt(t, 100.0, "aa", "bb", src, dst, sport, dport)


def test_keys_follow_the_remote_endpoint_in_both_directions():
    src = np.array([1, 2], dtype=np.int64); dst = np.array([2, 1], dtype=np.int64)
    sport = np.array([40000, 443], dtype=np.int64); dport = np.array([443, 40000], dtype=np.int64)
    k = endpoint_keys(src, dst, sport, dport, me=1)
    assert k[0] == k[1] == 2 * 65536 + 443


def test_profile_flags_only_unseen_endpoints_and_counts_inside_the_window():
    prof = EndpointProfile().fit(np.array([5, 5, 7], dtype=np.int64))
    assert prof.novel(np.array([5, 7, 9])).tolist() == [False, False, True]
    t = np.array([0.0, 1.0, 2.0, 10.0])
    assert windowed_count(t, np.array([True, True, True, True]), 5.0).tolist() == [1, 2, 3, 1]
    assert novelty_alert(t, np.array([9, 9, 9, 9], dtype=np.int64), prof, k=3, seconds=5.0).tolist() == [False, False, True, False]


def test_agent_with_a_learned_profile_alerts_on_a_new_endpoint_only():
    ip = lambda s: int.from_bytes(bytes(int(x) for x in s.split(".")), "big")
    known = endpoint_keys(np.array([ip(ME)]), np.array([ip(CLOUD)]), np.array([40000]), np.array([443]), ip(ME))
    ag = EdgeAgent(1, bundle(), novelty_k=3, known_endpoints=known)
    normal = [pkt(i * 0.1) for i in range(300)]
    out = ag.process(normal)
    assert not out["alert"].any()                                    # known endpoint: nothing to report
    attack = [pkt(30.0 + i * 0.05, dport=31337) for i in range(40)]  # same server, a port it never used
    out = ag.process(attack)
    assert out["alert"][3:].all() and not out["alert"][:2].any()     # alert from the third novel packet on
    after = ag.process([pkt(60.0 + i * 0.1) for i in range(100)])
    assert not after["alert"][-1]                                    # and it ends once the novel packets stop


def test_agent_without_the_option_is_unchanged():
    ag = EdgeAgent(1, bundle())
    out = ag.process([pkt(i * 0.1, dport=31337) for i in range(300)])
    assert not out["alert"].any() and ag.novelty_k is None
