"""Coordinator-side trusted-data check for the dataset autoencoder.

The coordinator holds a small set of trusted NORMAL rows (never sent anywhere). An update is tested by applying it to the current global model and
comparing the reconstruction error on those rows before and after: a data-poisoned client trains on attack traffic as if it were normal, so its
update raises the error on normal traffic. An update whose error ratio exceeds `max_ratio` is rejected, however many other clients agree with it.
Same idea as Coordinator.set_anchor in the live system (live/federation.py).

Optionally the coordinator also holds a few known ATTACK rows (`attack_rows`): an update that lowers the error on them by more than `attack_drop`
(ratio below 1 - attack_drop) is teaching the model that attacks are normal, and is rejected too.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from .model import Autoencoder, row_errors
from bcfl_ids.model import load_flat


@dataclass
class TrustedCheck:
    rows: torch.Tensor                     # trusted normal rows, already scaled
    max_ratio: float = 1.25
    attack_rows: torch.Tensor | None = None
    attack_drop: float | None = None       # e.g. 0.1: reject if the error on known attacks falls by more than 10%
    min_gap: float | None = None           # e.g. 1.0: reject if (error ratio on known attacks) / (error ratio on normal rows) is below this

    def _err(self, model, w, x) -> float:
        load_flat(model, w.clone())
        return float(row_errors(model, x.numpy()).mean())

    own_rows: dict | None = None           # {device: trusted normal rows of that device}: when set, client i's update is tested on ITS OWN device's rows

    def verdicts(self, model, w: torch.Tensor, updates: torch.Tensor, devices: list[int] | None = None) -> list[dict]:
        base = self._err(model, w, self.rows)
        base_att = self._err(model, w, self.attack_rows) if self.attack_rows is not None else None
        out = []
        for i, u in enumerate(updates):
            if self.own_rows is not None and devices is not None and devices[i] in self.own_rows:
                # An honest update trained on this device's normal traffic lowers the error on that traffic; a poisoned one (trained on attack
                # traffic) raises it. Pooled rows penalise honest updates whenever the clients' data differ.
                r = self.own_rows[devices[i]]
                ratio = self._err(model, w + u, r) / max(self._err(model, w, r), 1e-12)
            else:
                ratio = self._err(model, w + u, self.rows) / max(base, 1e-12)
            ok = bool(np.isfinite(ratio) and ratio <= self.max_ratio)
            att_ratio = None
            if base_att is not None:
                att_ratio = self._err(model, w + u, self.attack_rows) / max(base_att, 1e-12)
                if self.attack_drop is not None and att_ratio < 1.0 - self.attack_drop:
                    ok = False
                # An honest update makes normal traffic easier to reconstruct than attacks; one that learned the attacks does the reverse.
                if self.min_gap is not None and att_ratio < self.min_gap * ratio:
                    ok = False
            out.append({"ratio": ratio, "attack_ratio": att_ratio, "ok": ok})
        load_flat(model, w.clone())
        return out


def build_trusted(clients, scale, per_device: int = 100, seed: int = 0, max_ratio: float = 1.25, use_attack: bool = False, attack_per_device: int = 30,
                  attack_drop: float | None = None, donors: list[int] | None = None, own: bool = False, min_gap: float | None = None) -> TrustedCheck:
    """Trusted normal rows: `per_device` validation rows from each donor device (default all). Attack rows (optional) come from the donors' known-attack sample."""
    rng = np.random.default_rng(seed)
    donors = donors if donors is not None else [c.device for c in clients]
    xs, xa, own_rows = [], [], {}
    for c in clients:
        if c.device not in donors:
            continue
        xs.append(c.x_val_benign[rng.choice(len(c.x_val_benign), min(per_device, len(c.x_val_benign)), replace=False)])
        own_rows[c.device] = torch.from_numpy(scale.apply(xs[-1]))
        if use_attack and len(c.x_attack):
            xa.append(c.x_attack[rng.choice(len(c.x_attack), min(attack_per_device, len(c.x_attack)), replace=False)])
    rows = torch.from_numpy(scale.apply(np.concatenate(xs)))
    att = torch.from_numpy(scale.apply(np.concatenate(xa))) if xa else None
    return TrustedCheck(rows, max_ratio, att, attack_drop, own_rows=own_rows if own else None, min_gap=min_gap)
