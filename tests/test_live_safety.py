"""Safeguards added after the 24-hour soak: drift gate, attack-retention guard, trusted-data check, confirmation delay."""
import numpy as np
import torch

from bcfl_ae.model import initial_weights
from experiments_ae.lab_false_alerts import confirm
from live.edge import ClientUpdate, EdgeAgent
from live.extractor import NAMES
from live.federation import Coordinator, LiveFederation, ModelRegistry
from live.scoring import ModelBundle


def bundle(meta=None) -> ModelBundle:
    return ModelBundle(initial_weights(0).numpy(), np.zeros(115, dtype=np.float32), np.ones(115, dtype=np.float32), 1.0, 5, meta or {"description": "test"}, list(NAMES))


class Fake:
    def __init__(self, device, drift=0.01, alert_ratio=None):
        self.device, self.drift, self.alert_ratio = device, drift, alert_ratio

    def ready(self):
        return True

    def drift_rate(self):
        return self.drift

    def make_update(self, w, cfg, n):
        g = torch.Generator().manual_seed(self.device)
        return ClientUpdate(self.device, torch.randn(w.shape, generator=g) * 0.01, 500)

    def error_stats(self, w):
        s = {"mean": 0.2, "std": 0.1, "q": {"0.95": 0.4, "0.99": 0.6, "0.995": 0.7, "0.999": 0.9}, "n": 100}
        if self.alert_ratio is not None:
            s["alert_ratio"] = self.alert_ratio
        return s

    def install(self, b):
        return 2


def fed_of(tmp_path, agents):
    coord = Coordinator(bundle(), ModelRegistry(tmp_path / "reg"))
    fed = LiveFederation(coord, {a.device: a for a in agents}, 10.0, 0.0)
    fed.agent_timeout = 5.0
    return fed


def test_confirmation_delay_reports_an_alert_only_after_it_has_lasted():
    t = np.arange(0.0, 20.0, 1.0)
    sm = np.zeros(20, dtype=bool)
    sm[3:12] = True      # a 9 s run
    sm[15:17] = True     # a 2 s run
    out = confirm(t, sm, 5.0)
    assert out[:8].sum() == 0 and out[8:12].all()      # the long run counts from second 8 on
    assert not out[15:17].any()                         # the short blip never becomes an alert
    assert (confirm(t, sm, 0.0) == sm).all()


def test_edge_agent_reads_its_confirmation_delay_from_the_model():
    b = bundle({"params": {"confirm_seconds": {"4": 7.0}}})
    assert EdgeAgent(4, b).confirm_s == 7.0
    assert EdgeAgent(5, b).confirm_s == 0.0


def test_drift_gate_skips_a_round_when_normal_traffic_has_not_changed(tmp_path):
    fed = fed_of(tmp_path, [Fake(d, drift=0.01) for d in range(1, 6)])
    fed.drift_min = 0.05
    rec = fed._round_direct(1)
    assert rec["version"] is None and "no drift" in rec["skipped"]
    assert fed.coord.registry.latest() == 1             # nothing was published


def test_drift_gate_lets_a_round_run_when_traffic_has_changed(tmp_path):
    fed = fed_of(tmp_path, [Fake(d, drift=0.2) for d in range(1, 6)])
    fed.drift_min = 0.05
    rec = fed._round_direct(1)
    assert rec["version"] == 2


def test_retention_guard_rejects_a_candidate_that_learned_to_accept_alerted_traffic(tmp_path):
    fed = fed_of(tmp_path, [Fake(d, drift=0.2, alert_ratio=0.5) for d in range(1, 6)])
    fed.coord.retention_min = 0.9
    rec = fed._round_direct(1)
    assert rec["version"] is None and rec["retention_guard"]["median_alert_ratio"] == 0.5
    assert fed.coord.registry.latest() == 1


def test_retention_guard_lets_a_normal_round_through(tmp_path):
    fed = fed_of(tmp_path, [Fake(d, drift=0.2, alert_ratio=1.0) for d in range(1, 6)])
    fed.coord.retention_min = 0.9
    assert fed._round_direct(1)["version"] == 2


def test_trusted_data_check_flags_an_update_that_makes_normal_traffic_look_worse(tmp_path):
    coord = Coordinator(bundle(), ModelRegistry(tmp_path / "reg"))
    rng = np.random.default_rng(0)
    coord.set_anchor(rng.normal(size=(300, 115)).astype(np.float32), 1.25)
    good = torch.zeros_like(coord.w)
    bad = torch.randn(coord.w.shape, generator=torch.Generator().manual_seed(1)) * 2.0
    ratios = coord._anchor_ratios(torch.stack([good, bad]))
    assert abs(ratios[0] - 1.0) < 1e-6
    assert ratios[1] > coord.anchor_max
