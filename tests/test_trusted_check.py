"""Coordinator trusted-data check for the dataset autoencoder."""
from types import SimpleNamespace

import numpy as np
import torch

from bcfl_ae.model import Autoencoder, initial_weights
from bcfl_ae.trusted import TrustedCheck, build_trusted
from bcfl_ids.scaler import Scale


def test_zero_update_passes_and_a_destructive_update_is_rejected():
    torch.manual_seed(0)
    model = Autoencoder()
    w = initial_weights(0)
    rows = torch.randn(200, 115)
    check = TrustedCheck(rows, max_ratio=1.25)
    big = torch.randn_like(w) * 5.0
    v = check.verdicts(model, w, torch.stack([torch.zeros_like(w), big]))
    assert v[0]["ok"] and abs(v[0]["ratio"] - 1.0) < 1e-6
    assert not v[1]["ok"] and v[1]["ratio"] > 1.25


def _update_towards(model, w, rows):
    from bcfl_ids.model import load_flat, to_flat

    load_flat(model, w.clone())
    opt = torch.optim.Adam(model.parameters(), 1e-2)
    for _ in range(50):
        opt.zero_grad()
        ((model(rows) - rows) ** 2).mean().backward()
        opt.step()
    return to_flat(model) - w


def test_known_attack_rows_reject_an_update_that_lowers_their_error():
    torch.manual_seed(0)
    model = Autoencoder()
    w = initial_weights(0)
    normal, attack = torch.randn(100, 115), torch.randn(100, 115) * 3 + 2
    check = TrustedCheck(normal, max_ratio=1e9, attack_rows=attack, attack_drop=0.1)
    # an update that moves the weights toward reconstructing the attack rows: train a few steps on them
    v = check.verdicts(model, w, _update_towards(model, w, attack).unsqueeze(0))
    assert v[0]["attack_ratio"] < 0.9 and not v[0]["ok"]


def test_gap_rule_rejects_an_update_that_helps_attacks_more_than_own_normal_rows():
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    normal, attack = rng.standard_normal((300, 115)).astype(np.float32), (rng.standard_normal((300, 115)) * 3 + 2).astype(np.float32)
    clients = [SimpleNamespace(device=d, x_val_benign=normal, x_attack=attack, y_attack=np.ones(300)) for d in (1, 2)]
    scale = Scale(np.zeros(115), np.ones(115))
    check = build_trusted(clients, scale, own=True, use_attack=True, max_ratio=1e9, min_gap=1.0)
    assert check.min_gap == 1.0 and set(check.own_rows) == {1, 2}
    model, w = Autoencoder(), initial_weights(0)
    honest = _update_towards(model, w, torch.from_numpy(normal))
    evading = _update_towards(model, w, torch.from_numpy(attack))
    v = check.verdicts(model, w, torch.stack([honest, evading]), [1, 2])
    assert v[0]["ok"] and not v[1]["ok"]
