"""One real update, cut into chunks, each as the integers a circuit takes.

    python zk/scripts/make_chunks.py <chunk size> <out folder> [--slack 1.2]

Same update, rounding and clipping as make_input.py. Chunk j gets its own squared-length bound (the chunk's own squared
length times the margin), standing in for a per-chunk limit the server would publish.
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch

from backend.state import Bundle
from bcfl_ids.config import SimConfig
from bcfl_ids.model import Detector, initial_weights
from bcfl_ids.scaler import aggregate_pooled, client_stats
from bcfl_ids.simulator import local_train

K = 16
size, out = int(sys.argv[1]), Path(sys.argv[2])
slack = float(sys.argv[sys.argv.index("--slack") + 1]) if "--slack" in sys.argv else 1.2
out.mkdir(parents=True, exist_ok=True)

torch.set_num_threads(2)
clients = Bundle().clients
scale = aggregate_pooled([client_stats(c.x_train) for c in clients])
c = clients[3]
update = local_train(Detector(), initial_weights(1), torch.from_numpy(scale.apply(np.asarray(c.x_train))), torch.from_numpy(np.asarray(c.y_train).astype(np.int64)),
                     SimConfig(batch_size=128, seed=1), torch.Generator().manual_seed(1))
u = update.numpy().astype(np.float64)
step = np.quantile(np.abs(u), 0.999) / (2 ** (K - 1) - 1)
q = np.clip(np.rint(u / step), -(2 ** (K - 1)), 2 ** (K - 1) - 1).astype(np.int64)
chunks = []
for j, start in enumerate(range(0, len(q), size)):
    part = q[start : start + size]
    bound2 = int(np.ceil(float((part * part).sum()) * slack))
    json.dump({"q": [str(int(v)) for v in part], "bound2": str(bound2)}, open(out / f"input_{j}.json", "w"))
    chunks.append({"chunk": j, "start": start, "n": len(part), "squared_length": int((part * part).sum()), "bound2": bound2})
json.dump({"total": len(q), "chunk_size": size, "chunks": chunks}, open(out / "chunks.json", "w"), indent=1)
print(f"{len(q)} numbers in {len(chunks)} chunks of up to {size}; sizes {[x['n'] for x in chunks]}")
