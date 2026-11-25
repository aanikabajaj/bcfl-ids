"""Drift scenarios and operator confirmation (experiments for docs/DRIFT_ADAPTATION.md)."""
import numpy as np

from bcfl_ae.model import initial_weights
from live import lab
from live.edge import EdgeAgent
from live.extractor import NAMES, Pkt
from live.scoring import ModelBundle
from live.sources import EndlessSource


def chunk(kind="", strength=1.0, device=3, seconds=300.0):
    src = EndlessSource(device, 1, attack_prob=0.0, drift_at=0.0 if kind else None, drift_kind=kind, drift_strength=strength)
    pk, _ = src.pop(seconds)
    return pk


def test_new_service_drift_adds_traffic_to_a_server_the_device_never_used():
    base, drift = chunk(), chunk("new_service", 10.0)
    assert len(drift) > len(base) + 500
    assert any(p.dport == 8443 or p.sport == 8443 for p in drift) and not any(p.dport == 8443 or p.sport == 8443 for p in base)


def test_timing_drift_compresses_behaviour_in_time():
    base, fast = chunk(device=5), chunk("timing", 1.0, device=5)
    assert len(fast) > 2.0 * len(base)        # 2.5x faster: the same behaviour in 40% of the time
    assert max(p.t for p in fast) < 300.0


def test_unknown_drift_kind_is_an_error():
    try:
        chunk("nonsense")
    except ValueError as e:
        assert "unknown drift kind" in str(e)
    else:
        raise AssertionError("expected ValueError")


def bundle(threshold):
    return ModelBundle(initial_weights(0).numpy(), np.zeros(115, dtype=np.float32), np.ones(115, dtype=np.float32), threshold, 5, {"description": "test"}, list(NAMES))


def pkts(n=400):
    return [Pkt(i * 0.1, 100.0 + (i % 7), "aa", "bb", "10.0.0.5", "10.0.0.2", 40000, 443) for i in range(n)]


def test_rows_the_operator_confirmed_become_training_material_even_when_alerted():
    plain = EdgeAgent(1, bundle(1e-12))                      # a threshold nothing stays under: every row is flagged and alerted
    plain.process(pkts())
    confirmed = EdgeAgent(1, bundle(1e-12))
    confirmed.confirm_from, confirmed.confirm_y = 0.0, np.zeros(400, dtype=np.int16)
    confirmed.process(pkts())
    assert plain.counters["kept_for_training"] < 40
    assert confirmed.counters["kept_for_training"] == 400


def test_confirmed_normal_rows_are_not_retention_evidence_but_unconfirmed_alerts_still_are():
    ag = EdgeAgent(1, bundle(1e-12))
    ag.confirm_from, ag.confirm_y = 0.0, np.zeros(400, dtype=np.int16)
    ag.process(pkts())
    assert len(ag.alert_rows) == 0
    other = EdgeAgent(1, bundle(1e-12))
    other.process(pkts())
    assert len(other.alert_rows) > 0
