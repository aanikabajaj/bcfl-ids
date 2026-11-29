"""Set the verdict warnings for the demonstration model: artifacts/demo/reliability.json.

Class means come from the same training sample the demo model was built on, and the track record from the validation
part, which that model did not train on. Run `python -m experiments.build_reliability` (needs data/processed).
"""
from __future__ import annotations

import json

import numpy as np
import torch

from bcfl_ids.config import DEMO_DIR
from bcfl_ids.data import load_clients
from bcfl_ids.model import Detector, load_flat
from bcfl_ids.reliability import fit
from bcfl_ids.scaler import Scale


def main() -> None:
    saved = np.load(DEMO_DIR / "model.npz")
    scale = Scale(saved["mean"], saved["std"])
    model = Detector()
    load_flat(model, torch.from_numpy(saved["weights"].astype(np.float32)))
    model.eval()
    frac = json.loads((DEMO_DIR / "meta.json").read_text())["train_fraction"]
    clients = load_clients(frac=frac, split="val")
    train_x = np.concatenate([scale.apply(np.asarray(c.x_train)) for c in clients])
    train_y = np.concatenate([np.asarray(c.y_train).astype(np.int64) for c in clients])
    ref_x = np.concatenate([scale.apply(np.asarray(c.x_test)) for c in clients])
    ref_y = np.concatenate([np.asarray(c.y_test).astype(np.int64) for c in clients])
    with torch.no_grad():
        probabilities = np.concatenate([torch.softmax(model(torch.from_numpy(ref_x[i : i + 100_000])), 1).numpy() for i in range(0, len(ref_x), 100_000)])
    reliability = fit(train_x, train_y, ref_x, ref_y, probabilities)
    (DEMO_DIR / "reliability.json").write_text(json.dumps(reliability.to_dict()))
    print(f"written; reference records {len(ref_y)}, distance limit {reliability.limit:.3f}")


if __name__ == "__main__":
    main()
