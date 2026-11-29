"""Why are some families confused? Train and validation parts only; the test part is never opened."""
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import balanced_accuracy_score as bacc

from bcfl_ids.config import CLASSES, DEVICE_IDS, PROCESSED_DIR


def sample(split, names, per_class, seed):
    rng = np.random.default_rng(seed)
    xs, ys, ds, pos = [], [], [], []
    for d in DEVICE_IDS:
        y = np.load(PROCESSED_DIR / f"device_{d}" / f"y_{split}.npy")
        x = np.load(PROCESSED_DIR / f"device_{d}" / f"X_{split}.npy", mmap_mode="r")
        for name in names:
            idx = np.flatnonzero(y == CLASSES.index(name))
            if not len(idx):
                continue
            pick = np.sort(rng.choice(idx, min(per_class, len(idx)), replace=False))
            xs.append(np.asarray(x[pick]))
            ys.append(np.full(len(pick), CLASSES.index(name)))
            ds.append(np.full(len(pick), d))
    return np.concatenate(xs), np.concatenate(ys), np.concatenate(ds)


GROUPS = {
    "gafgyt tcp/udp": ("gafgyt_tcp", "gafgyt_udp"),
    "gafgyt junk/combo": ("gafgyt_junk", "gafgyt_combo"),
    "mirai floods": ("mirai_ack", "mirai_syn", "mirai_udp", "mirai_udpplain"),
}

for label, names in (GROUPS.items() if __name__ == "__main__" else ()):
    x, y, d = sample("train", names, 3000, 1)
    xv, yv, dv = sample("val", names, 3000, 2)
    hold = np.random.default_rng(0).random(len(y)) < 0.2
    rf = RandomForestClassifier(150, n_jobs=8, random_state=0, min_samples_leaf=2).fit(x[~hold], y[~hold])
    print(f"\n== {label}  (chance {1 / len(names):.2f})")
    print(f"  one model for all devices: same period {bacc(y[hold], rf.predict(x[hold])):.3f}  later period (val) {bacc(yv, rf.predict(xv)):.3f}")
    same, later = [], []
    for dev in DEVICE_IDS:
        tr, va = (d == dev) & ~hold, dv == dev
        if len(np.unique(y[tr])) < 2:
            continue
        m = RandomForestClassifier(100, n_jobs=8, random_state=0, min_samples_leaf=2).fit(x[tr], y[tr])
        same.append(bacc(y[(d == dev) & hold], m.predict(x[(d == dev) & hold])))
        later.append(bacc(yv[va], m.predict(xv[va])))
    print(f"  a model per device (mean):  same period {np.mean(same):.3f}  later period {np.mean(later):.3f}")
    print("  per device later:", [round(float(v), 2) for v in later])
    top = np.argsort(rf.feature_importances_)[::-1][:6]
    names_f = __import__("json").loads((PROCESSED_DIR / "features.json").read_text())
    print("  top features:", [names_f[i] for i in top])
    # how far the features moved between the two periods, in units of the train spread
    shift = np.abs(np.median(xv, 0) - np.median(x, 0)) / (x.std(0) + 1e-6)
    worst = np.argsort(shift)[::-1][:5]
    print("  most shifted:", [(names_f[i], round(float(shift[i]), 2)) for i in worst], " features shifted >0.5 sd:", int((shift > 0.5).sum()))

