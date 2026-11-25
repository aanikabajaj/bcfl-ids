"""Client data for the autoencoder: benign training rows only, plus attack rows that malicious clients may abuse."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from bcfl_ids.config import BENIGN, DEVICE_IDS, NUM_CLASSES, PROCESSED_DIR


@dataclass
class AEClient:
    device: int
    x_train: np.ndarray       # benign rows only, signed-log features, not yet scaled
    x_attack: np.ndarray      # a few attack rows: only a malicious client ever trains on these
    y_attack: np.ndarray
    x_val_benign: np.ndarray  # benign validation rows: the client reports error statistics from these
    base: Path

    def split(self, name: str):
        d = self.base / f"device_{self.device}"
        return np.load(d / f"X_{name}.npy", mmap_mode="r"), np.load(d / f"y_{name}.npy", mmap_mode="r")


def load_ae_clients(frac: float = 0.10, per_family: int = 300, val_cap: int = 5000, seed: int = 0, base: Path = PROCESSED_DIR, devices=DEVICE_IDS) -> list[AEClient]:
    clients = []
    for device in devices:
        d = base / f"device_{device}"
        rng = np.random.default_rng(seed + device)
        y_tr = np.asarray(np.load(d / "y_train.npy", mmap_mode="r"))
        x_tr = np.load(d / "X_train.npy", mmap_mode="r")
        benign = np.flatnonzero(y_tr == BENIGN)
        keep = np.sort(rng.choice(benign, size=max(1, int(len(benign) * frac)), replace=False))
        att = []
        for cls in range(1, NUM_CLASSES):
            idx = np.flatnonzero(y_tr == cls)
            if len(idx):
                att.append(rng.choice(idx, size=min(per_family, len(idx)), replace=False))
        att = np.sort(np.concatenate(att)) if att else np.empty(0, dtype=np.int64)   # a capture may hold no attack rows in its training window
        y_v = np.asarray(np.load(d / "y_val.npy", mmap_mode="r"))
        x_v = np.load(d / "X_val.npy", mmap_mode="r")
        vb = np.flatnonzero(y_v == BENIGN)
        vb = np.sort(rng.choice(vb, size=min(val_cap, len(vb)), replace=False))
        clients.append(AEClient(device, np.asarray(x_tr[keep]), np.asarray(x_tr[att]), y_tr[att].astype(np.int64), np.asarray(x_v[vb]), base))
    return clients
