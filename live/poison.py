"""A compromised edge agent, for the live poisoning demo and the fault tests. It detects normally; only what it sends to the
coordinator is hostile. Used only against this project's own virtual lab.

  sign_flip  trains honestly, then sends the reverse of its update, three times larger
  scaling    trains honestly, then sends its update ten times larger (model replacement)
  random     sends random noise of the size of an honest update
  flip       data poisoning, as in the dataset study (label_flip): trains ONLY on the traffic it was alerted about, as if it were normal
  evade      data poisoning: trains on the traffic it was alerted about, as if it were normal, so the shared model learns
             to accept the attack. The update looks like an honest one, so the trust gate is not expected to stop it.
"""
from __future__ import annotations

from collections import deque

import numpy as np
import torch

from bcfl_ae.federated import local_train
from bcfl_ae.model import Autoencoder
from bcfl_ids.config import SimConfig

from .edge import ClientUpdate, EdgeAgent

MODES = ("sign_flip", "scaling", "random", "lowrank", "evade", "flip", "honest")   # "honest" sends a normal update: the control that keeps the same devices out of the headline numbers


class PoisonedAgent(EdgeAgent):
    def __init__(self, *args, mode: str = "sign_flip", **kw) -> None:
        super().__init__(*args, **kw)
        if mode not in MODES:
            raise ValueError(f"unknown poisoning mode {mode}")
        self.mode = mode
        self.suspect_rows: deque = deque(maxlen=6000)    # rows this agent was alerted about: the traffic it wants accepted

    def process(self, pkts):
        res = super().process(pkts)
        if len(res["alert"]) and res["alert"].any():
            with self.lock:
                self.suspect_rows.extend(res["x"][res["alert"]])
        return res

    def make_update(self, global_w: torch.Tensor, cfg: SimConfig, round_no: int) -> ClientUpdate:
        if self.mode == "evade":
            with self.lock:
                suspects = list(self.suspect_rows)
                clean = list(self.train_rows)
            if len(suspects) >= 200 and len(clean) >= 200:
                reps = max(1, len(clean) // len(suspects))
                rows = np.concatenate([np.stack(clean[-6000:]), np.tile(np.stack(suspects), (reps, 1))]).astype(np.float32)
                x = torch.from_numpy(self._scale().apply(rows))
                gen = torch.Generator().manual_seed(cfg.seed * 1000 + round_no * 10 + self.device)
                return ClientUpdate(self.device, local_train(Autoencoder(), global_w, x, cfg, gen), len(x))
            return super().make_update(global_w, cfg, round_no)
        if self.mode == "flip":
            with self.lock:
                suspects = list(self.suspect_rows)
            if len(suspects) >= 200:
                x = torch.from_numpy(self._scale().apply(np.stack(suspects).astype(np.float32)))
                gen = torch.Generator().manual_seed(cfg.seed * 1000 + round_no * 10 + self.device)
                return ClientUpdate(self.device, local_train(Autoencoder(), global_w, x, cfg, gen), len(x))
            return super().make_update(global_w, cfg, round_no)
        honest = super().make_update(global_w, cfg, round_no)
        if self.mode == "honest":
            return honest
        if self.mode == "sign_flip":
            honest.delta = -3.0 * honest.delta
        elif self.mode == "scaling":
            honest.delta = 10.0 * honest.delta
        elif self.mode == "lowrank":
            # Noise built to pass the rank check: the first-layer part is a sum of two random outer products (rank 2), as concentrated as an honest
            # update; the rest is small noise. The size equals the honest update's.
            g = torch.Generator().manual_seed(round_no * 11 + self.device)
            n1 = 64 * 115
            w = sum(torch.outer(torch.randn(64, generator=g), torch.randn(115, generator=g)) for _ in range(2)).reshape(-1)
            d = torch.randn(honest.delta.shape, generator=g) * 0.02
            d[:n1] = w
            honest.delta = d * float(honest.delta.norm()) / float(d.norm())
        else:
            g = torch.Generator().manual_seed(round_no * 7 + self.device)
            honest.delta = torch.randn(honest.delta.shape, generator=g) * float(honest.delta.norm()) / np.sqrt(honest.delta.numel())
        return honest
