"""Gate fix, last step: cap 1500 rows per update + own-device trusted check, with the rank check (--rank-min 0.3), and with --anchor-primary on top.
Cells: attacker updates rejected / honest updates rejected / detection."""
import json

from bcfl_ids.config import ARTIFACTS_DIR

SRC = {"cap1500": "pl9g_cap1500", "+rank": "pl9g_rank", "+rank+primary": "pl9g_rank_primary"}


def f(x):
    return "-" if x is None else f"{x * 100:.0f}%"


def main() -> None:
    rows = {}
    for v, nm in SRC.items():
        for r in json.loads((ARTIFACTS_DIR / "results_lab" / f"{nm}.json").read_text())["runs"]:
            rows[(r["attack"] or "no attacker", len(r["attackers"]), v)] = r
    print("attack/n | " + " | ".join(f"{v}: atk-rej / hon-rej / det" for v in SRC))
    for a in ("no attacker", "random", "sign_flip", "flip", "evade"):
        for n in ((0,) if a == "no attacker" else (3, 4)):
            print(f"{a}/{n} | " + " | ".join("-" if (a, n, v) not in rows else f"{f(rows[(a, n, v)]['attacker_updates_rejected'])} / {f(rows[(a, n, v)]['honest_updates_rejected'])} / {rows[(a, n, v)]['detection']:.2f}" for v in SRC))


if __name__ == "__main__":
    main()
