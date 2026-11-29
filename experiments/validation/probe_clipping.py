"""Does the shared scale (standardise, clip to +-10) lose what separates the Mirai floods? Train and validation only."""
import json
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import balanced_accuracy_score as bacc

from bcfl_ids.config import PROCESSED_DIR, SimConfig, DEVICE_IDS
from bcfl_ids.data import load_clients
from bcfl_ids.simulator import shared_scale
from experiments.validation.probe_pairs import GROUPS, sample

clients = load_clients(frac=0.05, split="val")
scale, _ = shared_scale(clients, SimConfig(), [])
names = json.loads((PROCESSED_DIR / "features.json").read_text())
train = np.concatenate([c.x_train for c in clients])
z = (train - scale.mean) / scale.std
clipped = (np.abs(z) > 10).mean(0)
print("share of training values clipped: %.4f; features with >1%% clipped: %d; >20%%: %d" % (clipped.mean(), (clipped > 0.01).sum(), (clipped > 0.2).sum()))
print("worst:", [(names[i], round(float(clipped[i]), 2)) for i in np.argsort(clipped)[::-1][:8]])
x, y, d = sample("train", GROUPS["mirai floods"], 3000, 1)
xv, yv, dv = sample("val", GROUPS["mirai floods"], 3000, 2)
for label, f in (("signed log", lambda a: a), ("scaled", lambda a: ((a - scale.mean) / scale.std).astype(np.float32)), ("scaled+clipped", scale.apply)):
    rf = RandomForestClassifier(100, n_jobs=8, random_state=0, min_samples_leaf=2).fit(f(x), y)
    pred = rf.predict(f(xv))
    print(f"{label:15s} mirai floods on val: {bacc(yv, pred):.3f}")
