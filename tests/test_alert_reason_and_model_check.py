"""Alerts name the rule that raised them, and a published model is installed only if it matches its recorded hash."""
import numpy as np

from live import lab
from live.edge import EdgeAgent
from live.explain_alert import endpoint_name, explain_alert
from live.federation import ModelMismatch
from live.profile import ServerVolumeVote
from live.sources import EndlessSource
from test_live_faults import Fake, bundle, federation, finish


def first_alert(agent, until=60):
    src = EndlessSource(2, seed=1, attack_prob=0.0)
    for t in range(1, until):
        pkts, _ = src.pop(float(t * 10))
        if pkts:
            res = agent.process(pkts)
            if res["alert"].any():
                return res, int(np.flatnonzero(res["alert"])[0])
    raise AssertionError("no alert")


def test_the_models_own_alert_comes_with_features():
    agent = EdgeAgent(2, bundle(threshold=0.0, window=5))        # everything is flagged
    res, j = first_alert(agent)
    out = explain_alert(agent, res, j)
    assert [r["rule"] for r in out["rules"]] == ["model"] and len(out["top_features"]) == 5


def test_a_volume_alert_says_what_was_sent_and_shows_no_model_features():
    agent = EdgeAgent(2, bundle(threshold=1e9, window=5))        # the model never flags
    agent.server_volume_vote = ServerVolumeVote(learn_seconds=100.0, factor=1.0, floor_packets=1, floor_bytes=1)
    agent._me = agent._ip(lab.device_ip(2))                      # a quiet device takes a while to work out its own address
    src = EndlessSource(2, seed=1, attack_prob=0.0)
    for t in range(1, 11):                                       # learn for 100 s
        pkts, _ = src.pop(float(t * 10))
        if pkts:
            agent.process(pkts)
    pkts, _ = src.pop(200.0)
    res = agent.process(sorted(pkts * 20, key=lambda p: p.t))     # twenty times the usual traffic
    j = int(np.flatnonzero(res["alert"])[0])
    out = explain_alert(agent, res, j)
    assert [r["rule"] for r in out["rules"]] == ["server_volume"]
    assert "limit" in out["rules"][0]["detail"] and out["top_features"] == []


def test_endpoint_name():
    assert endpoint_name(((10 << 24) | 5) * 65536 + 443) == "10.0.0.5:443"


def test_a_published_model_is_installed_after_its_hash_matches(tmp_path):
    agents = [Fake(d) for d in range(1, 9)]
    fed = federation(tmp_path, agents)
    (ev,) = [e for e in finish(fed) if e["type"] == "round"]
    assert ev["version"] and "ledger" in ev["hash_check"] and "rejected_model" not in ev
    assert all(a.installed == 1 for a in agents)


def test_a_swapped_model_file_is_not_installed(tmp_path):
    agents = [Fake(d) for d in range(1, 9)]
    fed = federation(tmp_path, agents)
    publish = fed.coord.registry.publish

    def publish_then_tamper(b, info):
        version = publish(b, info)
        path = fed.coord.registry.root / f"v{version}" / "model.npz"
        z = dict(np.load(path))
        z["weights"] = z["weights"] + 0.001
        np.savez_compressed(path, **z)
        return version

    fed.coord.registry.publish = publish_then_tamper
    (ev,) = [e for e in finish(fed) if e["type"] == "round"]
    assert "does not match" in ev["rejected_model"]
    assert all(a.installed == 0 for a in agents) and fed.swaps == []
    try:
        fed.coord.verified_load(ev["version"])
        raise AssertionError("loaded a tampered model")
    except ModelMismatch:
        pass
    assert fed.coord.current_bundle() is fed.coord.bundle          # a restarted agent does not take the file either
