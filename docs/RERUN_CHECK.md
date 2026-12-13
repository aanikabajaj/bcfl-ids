# Experiments rerun on 9 December 2026

The dataset experiments were run again on the current code, on the full dataset, with the results written to a separate folder. Nothing in `artifacts/results/` was touched. The full Python tests (411) and the contract tests (42) also passed that day.

Not rerun: the 24-hour soak and the live poisoning, chain-latency and fault-report studies. The live-lab, container-lab and zero-knowledge proof studies were rerun later on 9 December 2026 (last section).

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

## Live lab, container lab and proofs (rerun 9 December 2026, in a separate copy)

| Study | Saved | Rerun | Verdict |
|---|---|---|---|
| Simulated lab, saved model on saved lab data | 68.3% detection (135 of 180 windows), AUC 0.958 | identical | Reproduces exactly |
| Simulated lab, saved model on lab data rebuilt with today's code | 68.3% | 67.2% (132 of 180) | `live/extractor.py` changed after the saved data and model were built (jitter-feature columns differ), so the saved figure belongs to the earlier extractor |
| Simulated lab, model retrained from scratch | 68.3%, AUC 0.958 | 66.1% (128 of 180), AUC 0.957, false positives 1.66%, 14.8 alerts per hour | Same conclusion; a few points lower |
| Container lab (live traffic, 15 min) | AUC 0.975, detection 76.2%, false positives 1.09% | AUC 0.995, detection 73.3%, false positives 0.0% | Traffic is generated live, so it differs each run; same conclusion |
| Proof runs R1 to R9 (zero knowledge, 3 attackers) | F1 0.639 / 0.639 / 0.639 / 0.626 / 0.626 / 0.010 / 0.649 / 0.615 / 0.639 | identical in every run | Reproduces. Proved counts, unproven lists, devices left out (R5: 5, R8: 3) and the proof checks all match |
| Registry gas (R1, R2, R4, R8) | 3.83 M, 18.6 M, 45.1 M, 46.8 M | 3.83 M, 18.6 M, 45.1 M, 46.8 M | Reproduces (within 0.01%) |
| Run times (R1, R2, R3, R4, R5, R6, R7, R8, R9) | 381, 377, 1,398, 1,091, 1,067, 1,078, 1,012, 1,352, 771 s | 267, 271, 989, 881, 875, 846, 884, 874, 610 s | All faster on this day (machine was otherwise idle); quote times as machine-dependent |
| Native prover run (R10) | 378 s, F1 0.626 | 373 s, F1 0.626, 5 devices left out, gas 45.13 M | Reproduces |
| One proof per circuit, snarkjs (size 4,000 / all 23,819 / size and direction) | 2.3 / 16.0 / 4.5 s | 4.1 / 20.5 / 6.7 s | Slower, measured with a different harness including start-up; ordering and proof sizes (about 740 bytes) agree |
| One proof per circuit, native | 0.63 / 6.4 / 1.45 s | 1.6 / 4.9 / 2.3 s | Same ordering, native 2.5 to 4 times faster than snarkjs |

## Fixed on 13 December 2026: the thread-count mismatch above

The "different, because these scripts do not fix the thread count" table above was the known cause of `calibrate.py`, `tune.py`, `fog_eval.py`, `reliability_check.py` and `timestamp_check.py` not reproducing `run_grid.py`'s figures exactly. All five now default `--threads` to 2, matching `run_grid.py`. This makes a fresh run of any of them consistent with the others again; it does not change any already-saved result, and does not fix drift across different machines (that remains a stated limit, not a bug).
