"""The autoencoder: trained on benign traffic only. A record is anomalous when it reconstructs badly."""
from __future__ import annotations

import numpy as np
import torch
from torch import nn

from bcfl_ids.config import NUM_FEATURES

HIDDEN = (64, 32)


class Autoencoder(nn.Module):
    """115 -> 64 -> 32 -> 64 -> 115."""

    def __init__(self) -> None:
        super().__init__()
        a, b = HIDDEN
        self.net = nn.Sequential(
            nn.Linear(NUM_FEATURES, a), nn.ReLU(),
            nn.Linear(a, b), nn.ReLU(),
            nn.Linear(b, a), nn.ReLU(),
            nn.Linear(a, NUM_FEATURES),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def initial_weights(seed: int) -> torch.Tensor:
    """Server-generated starting weights as a flat vector, independent of global RNG state."""
    state = torch.random.get_rng_state()
    torch.manual_seed(seed)
    w = nn.utils.parameters_to_vector(Autoencoder().parameters()).detach().clone()
    torch.random.set_rng_state(state)
    return w


@torch.no_grad()
def row_errors(model: nn.Module, x: np.ndarray, chunk: int = 100_000) -> np.ndarray:
    """Mean squared reconstruction error per record. `x` must already be scaled."""
    out = np.empty(len(x), dtype=np.float32)
    for s in range(0, len(x), chunk):
        xb = torch.from_numpy(np.ascontiguousarray(x[s : s + chunk], dtype=np.float32))
        out[s : s + chunk] = ((model(xb) - xb) ** 2).mean(1).numpy()
    return out


@torch.no_grad()
def feature_errors(model: nn.Module, x: torch.Tensor) -> torch.Tensor:
    """Per-feature squared error, used to explain an alert: which features reconstruct worst."""
    return (model(x) - x) ** 2
