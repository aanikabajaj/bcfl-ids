"""Coordinator trusted-data check for the dataset autoencoder."""
import torch

from bcfl_ae.model import Autoencoder, initial_weights
from bcfl_ae.trusted import TrustedCheck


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


def test_known_attack_rows_reject_an_update_that_lowers_their_error():
    torch.manual_seed(0)
    model = Autoencoder()
    w = initial_weights(0)
    normal, attack = torch.randn(100, 115), torch.randn(100, 115) * 3 + 2
    check = TrustedCheck(normal, max_ratio=1e9, attack_rows=attack, attack_drop=0.1)
    # an update that moves the weights toward reconstructing the attack rows: train a few steps on them
    from bcfl_ids.model import load_flat, to_flat
    load_flat(model, w.clone())
    opt = torch.optim.Adam(model.parameters(), 1e-2)
    for _ in range(50):
        opt.zero_grad(); ((model(attack) - attack) ** 2).mean().backward(); opt.step()
    update = to_flat(model) - w
    v = check.verdicts(model, w, update.unsqueeze(0))
    assert v[0]["attack_ratio"] < 0.9 and not v[0]["ok"]
