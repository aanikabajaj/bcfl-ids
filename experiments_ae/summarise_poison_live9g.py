"""Summary of the gate fix study: live poisoning, 9 participants, own-device trusted check, with and without a cap on the rows an update is trained on.
Variants: nocap = pl9g_nocap (sign_flip/scaling/random) + pl9_own (flip/evade); cap3000, cap1500 = pl9g_cap*.
Cells: attacker updates rejected / honest updates rejected / detection."""
import json

from bcfl_ids.config import ARTIFACTS_DIR

SRC = {"nocap": ("pl9g_nocap", "pl9_own"), "cap3000": ("pl9g_cap3000",), "cap1500": ("pl9g_cap1500",)}


def f(x):
    return "-" if x is None else f"{x * 100:.0f}%"


def main() -> None:
    rows = {}
    for v, names in SRC.items():
        for nm in names:
            for r in json.loads((ARTIFACTS_DIR / "results_lab" / f"{nm}.json").read_text())["runs"]:
                rows[(r["attack"] or "no attacker", len(r["attackers"]), v)] = r
    print("attack/n | " + " | ".join(f"{v}: atk-rej / hon-rej / det" for v in SRC))
    attacks = ["no attacker", "sign_flip", "scaling", "random", "flip", "evade"]
    for a in attacks:
        for n in ((0,) if a == "no attacker" else (1, 2, 3, 4)):
            cells = []
            for v in SRC:
                r = rows.get((a, n, v))
                cells.append("-" if not r else f"{f(r['attacker_updates_rejected'])} / {f(r['honest_updates_rejected'])} / {r['detection']:.2f}")
            print(f"{a}/{n} | " + " | ".join(cells))


if __name__ == "__main__":
    main()
