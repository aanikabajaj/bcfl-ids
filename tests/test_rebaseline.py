"""Operator-confirmed re-baseline: the pieces added for lasting changes in normal behaviour (docs/DRIFT_ADAPTATION.md)."""
from argparse import Namespace

import numpy as np
import pytest

from bcfl_ids.config import NUM_FEATURES
from live import lab
from live.edge import EdgeAgent
from live.rebaseline import apply_profile, crossfit_errors, operator_labels, threshold_from_errors, transient_novel_keep
from live.sources import STEADY, EndlessSource


def test_operator_labels_miss_whole_stretches_and_leave_truth_alone():
    y = np.array([0, 3, 3, -1, 0], dtype=np.int16)
    assert operator_labels(y, 0.0, 7, 1, 100.0) is y
    all_missed = operator_labels(y, 1.0, 7, 1, 100.0)
    assert all_missed.tolist() == [0, 0, 0, -1, 0]           # attack rows confirmed as normal, cooldown rows untouched
    assert y.tolist() == [0, 3, 3, -1, 0]                    # the scoring labels are not changed
    # one decision per device and 60 s stretch, and roughly the requested share of stretches
    assert all(np.array_equal(operator_labels(y, 0.3, 7, 1, 120.0), operator_labels(y, 0.3, 7, 1, t)) for t in (121.0, 150.0, 179.9))
    missed = np.mean([operator_labels(y, 0.3, 7, 1, 60.0 * i)[1] == 0 for i in range(2000)])
    assert 0.25 < missed < 0.35


def test_endpoint_check_keeps_persistent_new_service_and_drops_short_bursts():
    # 10 one-minute buckets: a known server, a new service in every bucket, an attack target in one bucket, a scan hitting each address once
    t, k = [], []
    for minute in range(10):
        for s in range(0, 60, 5):
            t += [minute * 60 + s] * 2
            k += [1, 2]
    t += [200.0] * 50 + [300.0 + i for i in range(20)]
    k += [3] * 50 + list(range(100, 120))
    t, k = np.array(t, dtype=float), np.array(k, dtype=np.int64)
    keep = transient_novel_keep(t, k, known=np.array([1]), persist=0.2)
    assert keep[k == 1].all() and keep[k == 2].all()
    assert not keep[k == 3].any() and not keep[k >= 100].any()
    assert transient_novel_keep(t, k, known=np.unique(k), persist=0.2).all()      # nothing novel, nothing dropped


def test_endpoint_check_with_burst_keeps_steady_churn_and_drops_spikes():
    # 10 one-minute buckets: a known server, 20 one-off new endpoints in every bucket (churn), and 200 more rows of one new target in minute 3
    t, k, next_key = [], [], 100
    for minute in range(10):
        t += [minute * 60.0 + s for s in range(30)] + [minute * 60.0 + s for s in range(20)]
        k += [1] * 30 + list(range(next_key, next_key + 20))
        next_key += 20
    t += [200.0] * 200
    k += [3] * 200
    t, k = np.array(t), np.array(k, dtype=np.int64)
    bucket = t // 60
    plain = transient_novel_keep(t, k, known=np.array([1]), persist=0.2)
    assert not plain[k >= 3].any()                                      # without burst, churn goes too
    keep = transient_novel_keep(t, k, known=np.array([1]), persist=0.2, burst=2.0)
    assert not keep[k == 3].any()
    assert keep[(k >= 100) & (bucket != 3)].all() and not keep[(k >= 100) & (bucket == 3)].any()
    assert keep[k == 1].all()
    # no steady churn: the median bucket holds none, so the result is the plain check's
    quiet = (k == 1) | (k == 3)
    assert np.array_equal(transient_novel_keep(t[quiet], k[quiet], np.array([1]), 0.2, burst=2.0),
                          transient_novel_keep(t[quiet], k[quiet], np.array([1]), 0.2))


def test_threshold_rule():
    smooth = np.linspace(0.0, 1.0, 1001)
    heavy = np.concatenate([np.linspace(0.0, 1.0, 980), np.full(21, 50.0)])
    assert threshold_from_errors(smooth, q=0.99) == pytest.approx(0.99)
    assert threshold_from_errors(smooth, q=0.99, q_lo=0.97) == pytest.approx(0.97)      # light tail: the low quantile
    assert threshold_from_errors(heavy, q=0.99, q_lo=0.97) == pytest.approx(50.0)       # heavy tail: the high one
    assert threshold_from_errors(smooth, q=0.99, margin=2.0) == pytest.approx(1.98)


def test_crossfit_scores_every_row_out_of_sample():
    import torch

    from bcfl_ae.federated import ae_config
    from bcfl_ae.model import Autoencoder
    from bcfl_ids.model import to_flat

    torch.manual_seed(0)
    w0 = to_flat(Autoencoder()).clone()
    x = torch.randn(200, NUM_FEATURES)
    cfg = ae_config(defence="fedavg", rounds=1, seed=0, lr=1e-3, local_epochs=1)
    errors = crossfit_errors(w0, x, cfg, seed=3, folds=4)
    assert errors.shape == (200,) and np.isfinite(errors).all() and (errors > 0).all()
    assert np.array_equal(errors, crossfit_errors(w0, x, cfg, seed=3, folds=4))         # repeatable


def test_churn_adds_new_endpoints_to_normal_traffic_only_when_asked():
    def endpoints(churn):
        src = EndlessSource(2, seed=1, attack_prob=0.0, churn=churn)
        pkts, y = src.pop(600.0)
        return {p.dst_ip for p in pkts if p.dst_ip.startswith("198.18.")}, y, len(pkts)

    none, _, n0 = endpoints(0)
    some, y, n1 = endpoints(20)
    assert not none and len(some) > 20 and n1 > n0
    assert (y == 0).all()                                                               # churn is normal traffic
    assert lab.device_ip(2)


def test_varied_churn_differs_in_sizes_and_ports_and_stays_normal():
    def churn(style):
        src = EndlessSource(2, seed=1, attack_prob=0.0, churn=40, churn_style=style)
        pkts, y = src.pop(600.0)
        mine = [p for p in pkts if p.dst_ip.startswith("198.18.")]     # packets the device sends to churn servers
        return {p.dport for p in mine}, {p.size for p in mine}, y

    ports, sizes, _ = churn("uniform")
    assert ports == {443} and max(sizes) - min(sizes) <= 16
    ports, sizes, y = churn("varied")
    assert len(ports) > 20 and max(sizes) - min(sizes) > 800
    assert (y == 0).all()
    with pytest.raises(ValueError):
        EndlessSource(2, churn_style="other")


def test_session_churn_and_steady_attacker():
    def pop(**kw):
        return EndlessSource(2, seed=1, attack_prob=0.0, **kw).pop(1500.0)

    pkts, _ = pop(churn=120, churn_session=60.0)
    minutes = {int(p.t // 60) for p in pkts if p.dst_ip.startswith("198.18.")}
    assert len(minutes) <= 5 * 3                                    # each of the 5 chunks keeps its churn within a few minutes
    plain, y0 = pop()
    pkts, y = pop(steady=30.0, steady_from=600.0)
    mine = np.array([p.dst_ip.startswith("198.19.") or p.src_ip.startswith("198.19.") for p in pkts])
    assert np.array_equal(y == STEADY, mine) and mine.any() and (y[~mine] == 0).all()
    assert min(p.t for p, m in zip(pkts, mine) if m) >= 600.0
    per_minute = {int(p.t // 60) for p, m in zip(pkts, mine) if m}
    assert per_minute == set(range(10, 25))                          # in every minute from the start time on
    assert len(pkts) - int(mine.sum()) == len(plain)                 # the other traffic is unchanged
    assert len({p.dst_ip for p in pkts if p.dst_ip.startswith("198.19.")}) > 300


def test_tracked_training_rows_stay_aligned_with_their_endpoint():
    from live.scoring import ModelBundle
    from live.own_model import fit_own

    rng = np.random.default_rng(0)
    w, mean, std, thr, meta = fit_own(rng.normal(size=(400, NUM_FEATURES)).astype(np.float32), epochs=1, seed=0, q=0.999)
    bundle = ModelBundle(w, mean, std, 1e9, 2.0, meta, [f"f{i}" for i in range(NUM_FEATURES)])   # a threshold so high that nothing alerts
    agent = EdgeAgent(2, bundle)
    agent.track_endpoints = True
    src = EndlessSource(2, seed=1, attack_prob=0.0)
    for t in range(1, 61):
        pkts, _ = src.pop(float(t * 10))
        if pkts:
            agent.process(pkts)
    assert len(agent.train_rows) > 0 and len(agent.train_meta) == len(agent.train_rows)
    assert len(agent.known_keys) > 0
    assert all(len(m) == 3 for m in agent.train_meta)                                    # (time, endpoint, true label)
    times = [m[0] for m in agent.train_meta]
    assert len(agent.val_times) == len(agent.val_rows)
    assert times == sorted(times)                                                        # what --rebaseline-confirmed-only relies on


def _args(**kw):
    base = dict(profile="drift-repair", operator_confirm_after=600.0, rebaseline="", rebaseline_crossfit=False, rebaseline_adaptive=False,
                rebaseline_novel_persist=None, rebaseline_novel_burst=None, rebaseline_confirmed_only=None, min_rows=None)
    return Namespace(**{**base, **kw})


def test_drift_repair_profile():
    a = _args()
    apply_profile(a)
    assert (a.rebaseline, a.rebaseline_crossfit, a.rebaseline_adaptive, a.rebaseline_novel_persist, a.min_rows) == ("local", True, True, 0.2, 100)
    assert a.rebaseline_confirmed_only is True
    assert (a.rebaseline_novel_shape, a.rebaseline_novel_burst) == (250, 0.0)
    earlier = _args(rebaseline_novel_burst=2.0)
    apply_profile(earlier)
    assert (earlier.rebaseline_novel_shape, earlier.rebaseline_novel_burst) == (0, 2.0)  # asking for the burst rule gets it
    chosen = _args(rebaseline_novel_shape=500)
    apply_profile(chosen)
    assert chosen.rebaseline_novel_shape == 500
    explicit = _args(rebaseline_novel_persist=0.0, rebaseline_novel_burst=0.0, min_rows=500, rebaseline_confirmed_only=False)
    apply_profile(explicit)
    assert (explicit.rebaseline_novel_shape, explicit.rebaseline_novel_burst) == (0, 0.0)  # burst 0 gets the plain check back
    assert explicit.rebaseline_novel_persist == 0.0 and explicit.min_rows == 500        # explicit values win
    assert explicit.rebaseline_confirmed_only is False
    with pytest.raises(SystemExit):
        apply_profile(_args(operator_confirm_after=0.0))
    with pytest.raises(SystemExit):
        apply_profile(_args(rebaseline="federated"))


def test_shape_check_keeps_quiet_sessions_and_drops_floods_and_sprays():
    # one minute in ten holds a session of 60 new endpoints (12 rows each); another holds a flood at one endpoint; another a spray of 400
    session_t = np.full(720, 30.0)
    session_k = np.repeat(np.arange(100, 160), 12)
    flood_t = np.full(500, 130.0)
    flood_k = np.full(500, 7)
    spray_t = np.full(400, 250.0)
    spray_k = np.arange(1000, 1400)
    usual_t = np.arange(0.0, 600.0, 1.0)
    usual_k = np.ones(len(usual_t), dtype=np.int64)
    t = np.concatenate([session_t, flood_t, spray_t, usual_t])
    k = np.concatenate([session_k, flood_k, spray_k, usual_k])
    known = np.array([1])
    keep = transient_novel_keep(t, k, known, 0.2, shape=250)
    assert keep[:720].all() and not keep[720:1620].any() and keep[1620:].all()
    assert not transient_novel_keep(t, k, known, 0.2, burst=2.0)[:720].all()     # the burst rule drops the session
