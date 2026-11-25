"""Summarise drift runs by period: python -m experiments_ae.drift_report A_frozen A_plain ... (logs runtime/drift2_<name>.jsonl)."""
import json
import sys

import numpy as np

BINS = [(0, 3600, "before drift"), (3600, 4200, "drift, unconfirmed"), (4200, 7200, "confirm +0..50 min"), (7200, 10800, "2-3 h"), (10800, 14500, "3-4 h")]


def cell(rows, lo, hi):
    s = [x for x in rows if lo < x["stream_t"] <= hi]
    d = [x["window_smoothed"]["detection"] for x in s if x["window_smoothed"]["detection"] is not None]
    f = [x["window_smoothed"]["fpr"] for x in s if x["window_smoothed"]["fpr"] is not None]
    return (float(np.mean(d)) if d else float("nan"), float(np.mean(f)) if f else float("nan"))


def main() -> None:
    print(f"{'':16}" + "".join(f"{b[2]:>24}" for b in BINS))
    for n in sys.argv[1:]:
        try:
            rows = [json.loads(l) for l in open(rf"runtime/drift2_{n}.jsonl", encoding="utf-8-sig") if l.strip()]
        except OSError:
            print(n, "missing")
            continue
        cells = [cell(rows, lo, hi) for lo, hi, _ in BINS]
        print(f"{n:16}" + "".join(f"{'det %.2f fpr %.2f' % c:>24}" for c in cells), f" t={int(rows[-1]['stream_t'])} thr={rows[-1]['threshold']:.2f} v={rows[-1]['model_version']}")


if __name__ == "__main__":
    main()
