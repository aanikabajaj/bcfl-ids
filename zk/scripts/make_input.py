"""A real update from the demonstration data, as the integers the circuit takes.

    python zk/scripts/make_input.py <n> <out.json> [--slack 1.2]

The update is one device's change after one round of local training. It is rounded to integers (scale chosen so almost all
values fit in 16 bits, the rest are clipped) and the first n of them are written. `bound2` is the squared length with a
margin, standing in for the limit the server would publish.
"""
import json
import sys

import numpy as np
import torch

from backend.state import Bundle
from bcfl_ids.config import SimConfig
from bcfl_ids.model import Detector, initial_weights
from bcfl_ids.scaler import aggregate_pooled, client_stats
from bcfl_ids.simulator import local_train

K = 16
n, out = int(sys.argv[1]), sys.argv[2]
slack = float(sys.argv[sys.argv.index("--slack") + 1]) if "--slack" in sys.argv else 1.2

torch.set_num_threads(2)
clients = Bundle().clients
scale = aggregate_pooled([client_stats(c.x_train) for c in clients])
c = clients[3]
cfg = SimConfig(batch_size=128, seed=1)
update = local_train(Detector(), initial_weights(1), torch.from_numpy(scale.apply(np.asarray(c.x_train))), torch.from_numpy(np.asarray(c.y_train).astype(np.int64)), cfg, torch.Generator().manual_seed(1))
u = update.numpy().astype(np.float64)
step = np.quantile(np.abs(u), 0.999) / (2 ** (K - 1) - 1)  # 99.9% of values fit; the rest are clipped
q = np.clip(np.rint(u / step), -(2 ** (K - 1)), 2 ** (K - 1) - 1).astype(np.int64)
if n > len(q):
    raise SystemExit(f"the update has only {len(q)} numbers")
q = q[:n]
bound2 = int(np.ceil(float((q * q).sum()) * slack))
json.dump({"q": [str(int(v)) for v in q], "bound2": str(bound2)}, open(out, "w"))
print(f"n={n}  squared length {int((q * q).sum())}  bound2 {bound2}  clipped {int((np.abs(u / step)[:n] > 2 ** (K - 1) - 1).sum())} values  step {step:.3e}")
