"""Coordinator checks on updates: rank share (random noise), attack replay (updates that teach the model to accept known attacks), peer cosines."""
import numpy as np
import torch

from bcfl_ae.model import Autoencoder, initial_weights
from live.edge import ClientUpdate
from live.extractor import NAMES
from live.federation import Coordinator, ModelRegistry
from live.scoring import ModelBundle


def bundle() -> ModelBundle:
    return ModelBundle(initial_weights(0).numpy(), np.zeros(115, dtype=np.float32), np.ones(115, dtype=np.float32), 1.0, 5, {"description": "test"}, list(NAMES))


def low_rank_update(n: int, seed: int, scale: float = 0.01) -> torch.Tensor:
    """An update with the structure of a gradient: first-layer part built from two directions, the rest small."""
    g = torch.Generator().manual_seed(seed)
    d = torch.randn(n, generator=g) * scale * 0.05
    w = torch.outer(torch.randn(64, generator=g), torch.randn(115, generator=g)) * scale
    d[: 64 * 115] = w.reshape(-1)
    return d


def test_peer_cosines_separate_a_lone_outlier_direction():
    g = torch.Generator().manual_seed(0)
    shared = torch.randn(500, generator=g)
    honest = torch.stack([shared + 0.3 * torch.randn(500, generator=g) for _ in range(4)])
    noise = torch.randn(1, 500, generator=g)
    c = Coordinator.peer_cosines(torch.cat([honest, noise]))
    assert min(c[:4]) > 0.5 and abs(c[4]) < 0.2


def test_rank_share_is_high_for_gradient_like_updates_and_low_for_isotropic_noise():
    n = initial_weights(0).numel()
    honest = Coordinator.rank_share(low_rank_update(n, 1))
    noise = Coordinator.rank_share(torch.randn(n, generator=torch.Generator().manual_seed(2)) * 0.01)
    assert honest > 0.9 and noise < 0.25


def test_rank_check_rejects_noise_and_keeps_honest_updates(tmp_path):
    coord = Coordinator(bundle(), ModelRegistry(tmp_path / "reg"))
    coord.rank_min = 0.4
    n = coord.w.numel()
    updates = [ClientUpdate(d, low_rank_update(n, d), 1000) for d in range(1, 5)]
    updates.append(ClientUpdate(9, torch.randn(n, generator=torch.Generator().manual_seed(9)) * 0.01, 1000))
    coord.begin_round(updates)
    rec = {r["client"]: r for r in coord._pending["records"]}
    assert not rec[9]["included"] and "not built from traffic" in rec[9]["reason"]
    assert all(rec[d]["rank_share"] > 0.9 for d in range(1, 5))


def test_attack_replay_rejects_an_update_that_lowers_the_error_on_attack_rows(tmp_path):
    coord = Coordinator(bundle(), ModelRegistry(tmp_path / "reg"))
    # Attack rows are far from anything the model has seen, so their error is large; train a copy of the model on them to get a
    # genuine "learn the attack as normal" update.
    rng = np.random.default_rng(0)
    attack = (rng.normal(size=(200, 115)) * 3 + 2).astype(np.float32)
    coord.set_attack_replay(attack, 0.8)
    from bcfl_ids.model import load_flat
    m = Autoencoder()
    load_flat(m, coord.w.clone())
    opt = torch.optim.SGD(m.parameters(), lr=0.01)
    x = torch.from_numpy(attack)
    for _ in range(200):
        opt.zero_grad()
        ((m(x) - x) ** 2).mean().backward()
        opt.step()
    learned = torch.nn.utils.parameters_to_vector(m.parameters()).detach() - coord.w
    ratios = coord._anchor_ratios(torch.stack([torch.zeros_like(coord.w), learned]), coord.attack_rows)
    assert abs(ratios[0] - 1.0) < 1e-6 and ratios[1] < 0.8
    coord.begin_round([ClientUpdate(1, learned, 1000), ClientUpdate(2, torch.zeros_like(coord.w), 1000)])
    rec = {r["client"]: r for r in coord._pending["records"]}
    assert not rec[1]["included"] and "known attack traffic" in rec[1]["reason"]
    assert rec[1]["attack_ratio"] < 0.8 and abs(rec[2]["attack_ratio"] - 1.0) < 1e-3


def test_own_device_anchor_tests_each_update_on_its_own_devices_rows(tmp_path):
    """An update trained on device 1's rows lowers the error there, but raises the error on device 2's different rows: the pooled test sees the
    rise, the own-device test judges each update on its own device and passes it."""
    coord = Coordinator(bundle(), ModelRegistry(tmp_path / "reg"))
    rng = np.random.default_rng(0)
    rows1 = (rng.normal(size=(200, 115)) * 0.5).astype(np.float32)
    rows2 = (rng.normal(size=(200, 115)) * 3 + 2).astype(np.float32)
    coord.set_anchor(np.concatenate([rows1, rows2]), 1.25, by_device={1: rows1, 2: rows2})
    from bcfl_ids.model import load_flat
    m = Autoencoder()
    load_flat(m, coord.w.clone())
    opt = torch.optim.SGD(m.parameters(), lr=0.01)
    x = torch.from_numpy(rows1)
    for _ in range(100):
        opt.zero_grad(); ((m(x) - x) ** 2).mean().backward(); opt.step()
    u1 = torch.nn.utils.parameters_to_vector(m.parameters()).detach() - coord.w
    stack = torch.stack([u1, torch.zeros_like(u1)])
    own = coord._own_anchor_ratios(stack, [1, 2], coord._anchor_ratios(stack))
    assert own[0] < 1.0 and abs(own[1] - 1.0) < 1e-6          # honest on its own rows: error falls; zero update: unchanged
    # the same update claimed by device 2 is judged on device 2's rows, where it does not help
    wrong = coord._own_anchor_ratios(stack, [2, 2], None)
    assert wrong[0] > own[0]


def test_update_row_cap_makes_update_sizes_comparable():
    """One epoch over more rows gives a larger update; capping the rows keeps honest updates of busy and quiet devices comparable."""
    from live.edge import EdgeAgent
    from bcfl_ids.config import SimConfig
    rng = np.random.default_rng(0)
    b = bundle()

    def update_norm(n_rows: int, cap):
        a = EdgeAgent(1, b)
        a.max_update_rows = cap
        a.train_rows.extend(list((rng.normal(size=(n_rows, 115)) * 0.5).astype(np.float32)))
        cfg = SimConfig(rounds=1, seed=0, lr=1e-3, local_epochs=1, batch_size=128)
        u = a.make_update(torch.from_numpy(b.weights).clone(), cfg, 1)
        return float(u.delta.norm()), u.n
    big, n_big = update_norm(6000, None)
    small, _ = update_norm(600, None)
    assert big > 2 * small                                 # the uncapped sizes differ by more than the gate's limit of 2x
    capped, n_capped = update_norm(6000, 600)
    assert n_capped == 600 and capped < 1.5 * small


def test_attack_replay_setter_stores_rows_as_float32():
    class Stub(Coordinator):
        def __init__(self):
            pass
    c = Stub()
    c.set_attack_replay(np.ones((3, 115)), 0.8)
    assert c.attack_rows.dtype == np.float32 and c.attack_min == 0.8
