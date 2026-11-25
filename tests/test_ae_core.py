"""Autoencoder core: model, smoothing, threshold voting, evaluation and a small federated run on synthetic data."""
import numpy as np
import pytest
import torch

from bcfl_ae.data import AEClient
from bcfl_ae.detect import DetectParams, agree_threshold, causal_vote, evaluate
from bcfl_ae.federated import ae_config, run_ae_simulation
from bcfl_ae.model import Autoencoder, initial_weights, row_errors
from bcfl_ids.config import DEVICE_IDS, NUM_FEATURES, NUM_CLASSES
from bcfl_ids.model import load_flat, to_flat
from bcfl_ids.scaler import Scale
from live.scoring import StreamVote


def make_world(tmp_path, n_benign=400, n_attack=200, seed=0):
    """Nine devices: benign rows near 0, class-8 'attack' rows shifted far away. Saved like the real processed data."""
    rng = np.random.default_rng(seed)
    clients = []
    for d in DEVICE_IDS:
        dev = tmp_path / f"device_{d}"
        dev.mkdir()
        for split in ("train", "val", "test"):
            xb = rng.normal(0, 1, (n_benign, NUM_FEATURES)).astype(np.float32)
            xa = rng.normal(6, 1, (n_attack, NUM_FEATURES)).astype(np.float32)
            np.save(dev / f"X_{split}.npy", np.concatenate([xb, xa]))
            np.save(dev / f"y_{split}.npy", np.array([0] * n_benign + [8] * n_attack, dtype=np.uint8))
        xtr = np.load(dev / "X_train.npy")
        clients.append(AEClient(d, xtr[:n_benign], xtr[n_benign:], np.full(n_attack, 8), np.load(dev / "X_val.npy")[:n_benign], tmp_path))
    return clients


def test_model_shape_and_flat_roundtrip():
    m = Autoencoder()
    w = to_flat(m)
    assert w.numel() == 115 * 64 + 64 + 64 * 32 + 32 + 32 * 64 + 64 + 64 * 115 + 115
    m2 = Autoencoder()
    load_flat(m2, w.clone())
    x = torch.randn(5, NUM_FEATURES)
    assert torch.allclose(m(x), m2(x))
    assert torch.equal(initial_weights(3), initial_weights(3))
    assert row_errors(m, x.numpy()).shape == (5,)


def test_causal_vote_matches_the_live_stream_vote():
    rng = np.random.default_rng(1)
    flags = rng.random(500) < 0.4
    for w in (1, 5, 20):
        offline = causal_vote(flags, w)
        v = StreamVote(w)
        live = np.array([v.push(bool(f)) for f in flags])
        assert np.array_equal(offline, live), f"window {w}"


def test_threshold_vote_ignores_one_liar():
    honest = [{"mean": 0.1, "std": 0.02, "q": {"0.99": 0.2}} for _ in range(8)]
    liar = [{"mean": 99.0, "std": 99.0, "q": {"0.99": 99.0}}]
    p = DetectParams(q=0.99)
    assert agree_threshold(honest + liar, p, trim=3) == pytest.approx(0.2)
    assert agree_threshold(honest + liar, p, trim=None) > 5  # without the trimmed vote one liar moves it


def test_evaluate_counts_and_streams(tmp_path):
    clients = make_world(tmp_path)
    m = Autoencoder()
    scale = Scale(np.zeros(NUM_FEATURES), np.ones(NUM_FEATURES))
    # an untrained model still reconstructs far-away rows worse, so a threshold between the two separates them
    errs_b = row_errors(m, clients[0].x_train)
    thr = float(np.quantile(errs_b, 0.99))
    out = evaluate(m, scale, thr, clients, DetectParams(window=5), "test")
    assert out["raw"]["tp"] + out["raw"]["fn"] == 9 * 200
    assert out["raw"]["fp"] + out["raw"]["tn"] == 9 * 400
    assert out["auc"] > 0.95
    assert out["smoothed"]["detection_rate"] > 0.9
    assert out["smoothed"]["false_positive_rate"] < 0.05


def test_federated_run_learns_and_gate_rejects_sign_flip(tmp_path):
    clients = make_world(tmp_path)
    cfg = ae_config(defence="proposed", rounds=6, seed=1, attack="sign_flip", n_attackers=2, lr=3e-3)
    r = run_ae_simulation(clients, cfg, DetectParams(window=5), eval_split="test")
    errs = [h["val_error"] for h in r["history"]]
    assert errs[-1] < errs[0]
    assert r["attacker_reject_rate"] > 0.8
    assert r["false_reject_rate"] < 0.1
    assert r["final"]["smoothed"]["detection_rate"] > 0.8


def test_every_attack_runs(tmp_path):
    from bcfl_ids.config import ATTACKS

    clients = make_world(tmp_path, n_benign=150, n_attack=150)
    for attack in ATTACKS:
        cfg = ae_config(defence="proposed", rounds=2, seed=1, attack=attack, n_attackers=3 if attack != "none" else 0)
        r = run_ae_simulation(clients, cfg, DetectParams(window=3), eval_split="test", eval_frac=0.3)
        assert r["final"]["raw"]["tp"] + r["final"]["raw"]["fn"] > 0, attack
