# Experiments rerun on 9 December 2026

The dataset experiments were run again on the current code, on the full dataset, with the results written to a separate folder. Nothing in `artifacts/results/` was touched. The full Python tests (411) and the contract tests (42) also passed that day.

Not rerun: the live-lab, container-lab and proof-timing studies (they need the lab, Docker or hours of live traffic each).

## Identical to the saved results

| Experiment | Runs | Result |
|---|---|---|
| Main grid (`run_grid`) | 444 saved, all matched | Every run identical |
| Attack naming, 8 ranges (`naming_eval`) | 33 | Every run identical |
| Median instead of trimmed mean (`median_eval`) | 33 | Every run identical |
| Copy check (`copycheck_eval`) | 36 | Every run identical |
| 8 ranges with copy check (`combined_eval`) | 36 | Every run identical |
| Attackers sharing a fog node (`fog_crowded`) | all 251 numbers | Identical |
| Explanation warning (`warning_eval`) | all 55 numbers | Identical |
| Dataset difficulty (`audit_data --frac 0.03`) | 99 numbers | 94 identical; logistic regression differs by at most 0.004 |

The saved dataset-difficulty results used a 3% sample (144,074 training and 42,375 test records), so the command needs `--frac 0.03`; without it the script uses 5% and gives a different sample (random forest macro F1 0.755 against 0.771). The README and report Appendix A now say so.

The grid file now has 477 runs, not 444: the extra 33 are fog runs added after the saved grid.

## Different, because these scripts do not fix the thread count

| Experiment | What moved | Conclusion |
|---|---|---|
| Fog against central gate (`fog_eval`) | Macro F1 cell means moved by at most 0.027. Attackers rejected: Fang 41% to 43% under fog, adaptive 15% to 14%. Central benign recall under label flip 0.880 to 0.978 | Holds. Fog is no worse and rejects more Fang and adaptive updates. The saved "fog has fewer false alarms under label flip" does not repeat (rerun: central 0.978, fog 0.969), so do not rely on it |
| Explanations (`explain_eval`) | Evidence removed at 5 features: 64.4% to 61.7% (top), 4.4% to 4.1% (random). Decisions flipped at 5: 76.8% to 81.4% | Holds |
| Reliability and clock checks (`reliability_check`, `timestamp_check`) | Retrained-model figures moved (for example unseen-device missed attacks at 90% confidence 0.82 to 0.44 on one device) | Known from 26 and 27 November (`REPORT_CHECK.md`): these scripts do not fix the thread count; the report states the retrained figures are one run |
| Calibration and tuning (`calibrate`, `tune`) | Tuning macro F1 moved by at most 0.011. Calibration: the honest cosine range is 0.33 to 0.89 (0.29 to 0.89 saved) and the honest size ratio 0.68 to 1.35 (0.67 to 1.35 saved); one plain-averaging run under random weights moved from 0.232 to 0.302 | The gate limits (cosine at least 0.1, size ratio at most 2.0) stay far outside the honest range; no chosen setting changes |

The rerun central-gate figures in the fog table equal the main grid's (for example 0.672 with no attacker), because both used two threads.
