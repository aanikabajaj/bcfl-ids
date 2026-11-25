"""Summary of the drift-gate + fixes soak (3 stream hours, seed 7, round every 600 s, --drift-min 0.05 plus --update-rows 1500 --anchor-rows 300
--anchor-own --rank-min 0.3 --anchor-primary). dg_drift_* add new_service drift (strength 10) at 3600 s; flip3 = devices 5, 6, 8 compromised (label-flip)."""
import json

from bcfl_ids.config import ARTIFACTS_DIR


def main() -> None:
    for k in ("dg_clean", "dg_flip3", "dg_drift_frozen", "dg_drift_clean", "dg_drift_flip3"):
        r = json.loads((ARTIFACTS_DIR / "results_lab" / f"{k}.json").read_text())
        rounds = r.get("rounds", [])
        att = {5, 6, 8} if "flip3" in k else set()
        run = [x for x in rounds if x.get("participants")]
        published = sum(1 for x in rounds if x.get("version") is not None)
        a_tot = a_rej = h_tot = h_rej = 0
        for x in run:
            for d in x["participants"]:
                rej = d in x.get("rejected", [])
                if d in att:
                    a_tot += 1; a_rej += rej
                else:
                    h_tot += 1; h_rej += rej
        s = r["smoothed"]
        print(f"{k:16s} rounds {len(rounds):2d} ran {len(run):2d} published {published:2d} | attackers rejected {a_rej}/{a_tot} | honest rejected {h_rej}/{h_tot} | detection {s['detection_rate']:.3f} fpr {s['false_positive_rate']:.4f}")


if __name__ == "__main__":
    main()
