"""Summary of the 9-participant live poisoning study (experiments_ae.poison_live --name pl9_none / pl9_pooled / pl9_own):
share of attacker updates rejected / honest updates rejected / detection / false-positive rate, per attack and number of compromised agents."""
import json

from bcfl_ids.config import ARTIFACTS_DIR

VARIANTS = ("none", "pooled", "own")


def f(x):
    return "-" if x is None else f"{x:.2f}"


def main() -> None:
    rows = {}
    for v in VARIANTS:
        for r in json.loads((ARTIFACTS_DIR / "results_lab" / f"pl9_{v}.json").read_text())["runs"]:
            rows[(r["attack"] or "no attacker", len(r["attackers"]), v)] = r
    print("attack/n | " + " | ".join(f"{v}: atk-rej / hon-rej / det / fpr" for v in VARIANTS))
    for k in sorted({(a, n) for a, n, _ in rows}, key=lambda x: (x[0] != "no attacker", x[0], x[1])):
        cells = []
        for v in VARIANTS:
            r = rows.get((k[0], k[1], v))
            cells.append("-" if not r else f"{f(r['attacker_updates_rejected'])} / {f(r['honest_updates_rejected'])} / {f(r['detection'])} / {r['false_positive_rate']:.3f}")
        print(f"{k[0]}/{k[1]} | " + " | ".join(cells))


if __name__ == "__main__":
    main()
