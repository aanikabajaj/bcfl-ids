"""The intrusion detector shared by all clients."""
from __future__ import annotations

import torch
from torch import nn

from .config import NUM_CLASSES, NUM_FEATURES


class Detector(nn.Module):
    """With `edges` (features x (bins+1), in scaled space) the network also sees, for every feature, how far the value
    reaches into each bin. This lets it tell apart values that are close together on the shared scale."""

    def __init__(self, edges: torch.Tensor | None = None) -> None:
        super().__init__()
        inputs = NUM_FEATURES
        if edges is not None:  # buffers, not parameters: they are agreed before training and are not averaged
            self.register_buffer("lo", edges[:, :-1].clone())
            self.register_buffer("width", (edges[:, 1:] - edges[:, :-1]).clamp_min(1e-4))
            inputs = NUM_FEATURES * edges.shape[1]
        self.binned = edges is not None
        self.net = nn.Sequential(
            nn.Linear(inputs, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, NUM_CLASSES),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.binned:
            x = torch.cat([x, ((x.unsqueeze(-1) - self.lo) / self.width).clamp(0, 1).flatten(-2)], -1)
        return self.net(x)


def initial_weights(seed: int, edges: torch.Tensor | None = None) -> torch.Tensor:
    """Server-generated starting weights, as a flat vector, so runs do not depend on client order."""
    state = torch.random.get_rng_state()
    torch.manual_seed(seed)
    w = nn.utils.parameters_to_vector(Detector(edges).parameters()).detach().clone()
    torch.random.set_rng_state(state)
    return w


def load_flat(model: nn.Module, w: torch.Tensor) -> None:
    nn.utils.vector_to_parameters(w, model.parameters())


def to_flat(model: nn.Module) -> torch.Tensor:
    return nn.utils.parameters_to_vector(model.parameters()).detach().clone()
