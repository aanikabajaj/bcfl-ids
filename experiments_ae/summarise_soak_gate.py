"""Summary of the 3-hour soak of the gate fix (live.lab_run --endless --hours 3 --federate, round every 600 s):
soak_fixed_* = --update-rows 1500 --anchor-rows 300 --anchor-own --rank-min 0.3 --anchor-primary; soak_default_* = none of them.
*_flip3 = devices 5, 6, 8 compromised with the 'flip' data-poisoning agent."""
import json

from bcfl_ids.config import ARTIFACTS_DIR


def main() -> None:
    for k in ("fixed_clean", "default_clean", "fixed_flip3", "default_flip3"):
        r = json.loads((ARTIFACTS_DIR / "results_lab" / f"soak_{k}.json").read_text())
        rounds = r["rounds"]
        att = {5, 6, 8} if "flip3" in k else set()
        a_tot = a_rej = h_tot = h_rej = 0
        published = sum(1 for x in rounds if x.get("version") is not None)
        for x in rounds:
            for d in x.get("participants", []):
                rej = d in x.get("rejected", [])
                if d in att:
                    a_tot += 1; a_rej += rej
                else:
                    h_tot += 1; h_rej += rej
        s = r["smoothed"]
        print(f"{k:14s} rounds {len(rounds):2d} published {published:2d} | attackers rejected {a_rej}/{a_tot} | honest rejected {h_rej}/{h_tot} "
              f"({100 * h_rej / max(h_tot, 1):.0f}%) | detection {s['detection_rate']:.3f} fpr {s['false_positive_rate']:.4f}")


if __name__ == "__main__":
    main()
