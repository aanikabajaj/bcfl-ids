"""Seed replication of the gate fix (3-hour soak, seeds 1 and 2; seed 7 is in summarise_soak_gate.py). rep_s<seed>_{hard,default}_flip3 = devices 5, 6, 8
compromised (label-flip) with / without --profile hardened; rep_s<seed>_hard_clean = hardened, nobody attacking, drift gate forced open (--drift-min 0.0001)
so that rounds run."""
import json

from bcfl_ids.config import ARTIFACTS_DIR


def main() -> None:
    for s in (1, 2):
        for k in ("hard_clean", "hard_flip3", "default_flip3"):
            r = json.loads((ARTIFACTS_DIR / "results_lab" / f"rep_s{s}_{k}.json").read_text())
            att = {5, 6, 8} if "flip3" in k else set()
            a_tot = a_rej = h_tot = h_rej = 0
            for x in r["rounds"]:
                for d in x.get("participants", []):
                    rej = d in x.get("rejected", [])
                    if d in att:
                        a_tot += 1; a_rej += rej
                    else:
                        h_tot += 1; h_rej += rej
            sm = r["smoothed"]
            print(f"seed {s} {k:14s} rounds run {sum(1 for x in r['rounds'] if x.get('participants')):2d} | attackers rejected {a_rej}/{a_tot} | honest rejected {h_rej}/{h_tot} | detection {sm['detection_rate']:.3f} fpr {sm['false_positive_rate']:.4f}")


if __name__ == "__main__":
    main()
