# Validation runs behind the attack-naming and adaptive-attacker choices

Everything here uses only the training and validation parts of N-BaIoT. The test part is opened by `experiments/naming_eval.py`,
`median_eval.py` and `copycheck_eval.py`. Run from the project folder.

| Script | Question | Recorded results in `artifacts/results/validation/` |
|---|---|---|
| `probe_pairs.py` | Can a random forest separate the confused attacks? | printed only |
| `probe_clipping.py` | Does scaling and clipping lose information? | printed only |
| `variants.py` | Which training change names attacks better? (`ple16` is the binned detector) | `variants.jsonl` |
| `false_alarms.py` | How many bins, and does a benign threshold help? | `false_alarms_median.jsonl`, `false_alarms_fourth.jsonl` |
| `adaptive.py` | Stricter direction, median, or a device vote against the adaptive attacker? | `adaptive.jsonl` |
| `honest_similarity.py` | How alike are honest devices' updates? | printed only |
| `copy_check.py` | Does a copy check hold against disguised attackers? | `copy_check.jsonl` |
| `fog_share.py` | Can a cross-group check save fog when two attackers share a node? (not reliably) | `fog_share.json` |
| `reliability_signals.py` | Which signal says a verdict is likely wrong? | `reliability_signals.json` |

`python -m experiments.validation.run_all <name>` repeats the last four sets; new results go to `runtime/validation/`.

Notes:

- These were written as temporary scripts and moved here afterwards. Paths were changed, and `variants.py` was adjusted for the
  detector's new signature.
- Several change the simulator from outside (monkeypatching) and do not change the package.
- `variants.py` builds its own binned network, written before `bins` existed in the package.
- 16 bins was run on the test data before 8 was chosen on validation, so the choice of 8 was prompted by a test result.
- Results depend on the thread count, as for the rest of the project.
