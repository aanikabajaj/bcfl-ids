"""Per-period summary of the combined drift runs (logs runtime/dr_<name>.jsonl): detection / false-positive rate before the drift, while it is
unconfirmed, after the operator's re-baseline, and over the last hours. Drift at 3600 s, re-baseline at 5100 s."""
import json
import sys

import numpy as np

BINS = [(0, 3600, "before drift"), (3600, 5100, "drift, unconfirmed"), (5100, 7200, "after re-baseline 0-35 min"), (7200, 10800, "2-3 h")]


def cell(rows, lo, hi):
    s = [x for x in rows if lo < x["stream_t"] <= hi]
    d = [x["window_smoothed"]["detection"] for x in s if x["window_smoothed"]["detection"] is not None]
    f = [x["window_smoothed"]["fpr"] for x in s if x["window_smoothed"]["fpr"] is not None]
    return (float(np.mean(d)) if d else float("nan"), float(np.mean(f)) if f else float("nan"))


def main() -> None:
    print(f"{'':20}" + "".join(f"{b[2]:>28}" for b in BINS))
    for n in sys.argv[1:]:
        rows = [json.loads(l) for l in open(rf"runtime/dr_{n}.jsonl", encoding="utf-8-sig") if l.strip()]
        print(f"{n:20}" + "".join(f"{'det %.2f fpr %.3f' % cell(rows, lo, hi):>28}" for lo, hi, _ in BINS), f" rounds={rows[-1]['rounds']}")


if __name__ == "__main__":
    main()
