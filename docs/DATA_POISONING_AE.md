# Data poisoning of the dataset autoencoder: a trusted-data check

Open point: the benign-only federated autoencoder (dataset, 9 clients) collapses when 3 of 9 clients poison their training data (`docs/RESULTS_AE.md`). Poisoning here means an attacker trains on attack traffic as if it were normal (`label_flip`, `scaling`, `targeted_evasion`; `adaptive_gate` also poisons while passing the gate). The update itself looks like an honest training step, so the trust gate and the aggregation rules do not catch it: with the full "proposed" stack, detection of all attack rows is 0.01 for label_flip and 0.00 for adaptive_gate at 3 attackers.

## What was added (off by default)
`bcfl_ae/trusted.py`, enabled with `run_ae_simulation(..., trusted_cfg={...})`. The coordinator holds a small set of trusted **normal** rows (100 per device, 900 in all, taken from the validation rows). For each update it compares the error on those rows with and without the update; an update that raises it by more than `max_ratio` is rejected like a gate failure, however many other clients agree. Optionally it also holds known **attack** rows (30 per device) and rejects an update that lowers their error by more than 10% (it is teaching the model that attacks are normal). Same idea as the trusted-data check of the live system. Tests: `tests/test_trusted_check.py`.

## Result (`experiments_ae/poison_data_defence.py`, `summarise_poison_data.py`; 153 runs, seeds 1-3, 20 rounds, 'proposed' stack plus the check)
Detection of all attack rows (the grid's metric; clean runs reach 1.00, the frozen-vector families cap the attack runs at about 0.8-0.9) / false-positive rate / share of honest updates rejected:

| Attack, attackers | Proposed, no check | + check 25% | + check 10% | + check 10% and known attacks |
|---|---|---|---|---|
| none | 1.00 / 0.010 / 0% | 0.91 / 0.016 / 44% | 1.00 / 0.011 / 66% | 1.00 / 0.095 / 78% |
| label_flip, 1 | 0.72 / 0.025 | 0.91 / 0.015 / 39% | 1.00 / 0.010 / 61% | 1.00 / 0.094 / 75% |
| label_flip, 2 | 0.69 / 0.029 | 0.82 / 0.017 / 40% | 0.91 / 0.025 / 57% | 0.90 / 0.105 / 79% |
| **label_flip, 3** | **0.01 / 0.017** | **0.91 / 0.026 / 27%** | 0.82 / 0.026 / 49% | 0.82 / 0.115 / 76% |
| label_flip, 4 | 0.00 / 0.045 | **0.00** / 0.046 / 9% | 0.81 / 0.020 / 49% | 0.70 / 0.107 / 80% |
| **adaptive_gate, 3** | **0.00 / 0.046** | 0.80 / 0.026 / 37% | 0.82 / 0.027 / 53% | 0.82 / 0.114 / 80% |
| adaptive_gate, 4 | 0.00 / 0.034 | 0.79 / 0.014 / 29% | 0.81 / 0.036 / 55% | 0.70 / 0.107 / 80% |
| targeted_evasion, 3 | 0.91 / 0.020 | 0.80 / 0.029 / 35% | 0.82 / 0.028 / 52% | 0.82 / 0.114 / 80% |
| scaling, 3 | 0.82 / 0.023 | 0.80 / 0.030 / 35% | 0.91 / 0.027 / 57% | 0.82 / 0.114 / 80% |

AUC at 3 attackers: label_flip 0.80 -> 0.98, adaptive_gate 0.82 -> 0.99 (check 25%); clean runs 0.993 -> 0.985.

## Reading it
- **It repairs the collapse.** At 3 of 9 poisoners the check recovers detection from about 0 to 0.8-0.9 and keeps the false-positive rate at 2-3%, and attacker updates are rejected in 75-95% of rounds.
- **It costs honest updates.** With the 25% limit 27-44% of honest updates are rejected, even with no attacker (the clients are non-IID: one device's update often raises the pooled error on the other devices' rows). Learning is slower and the clean model is a little worse (AUC 0.985 against 0.993). A tighter limit or the known-attack rows rejects more honest updates (50-80%) and, with attack rows, raises the false-positive rate to about 10%, so they are not worth it.
- **It fails at 4 of 9 with the 25% limit** (label_flip detection 0.00); the 10% limit holds there (0.81) at the price of 49% honest rejections.
- It does not help against attackers that do not raise the error on normal rows, and it assumes the coordinator holds trusted normal rows (here taken from the validation split, so the thresholds and the check share data; a deployment needs its own set).
- `targeted_evasion` and `scaling` at 3 were already handled by the existing stack; the check slightly lowers detection there (0.80 against 0.91 / 0.82 against 0.82) because it also rejects honest updates.

## Improvement: test each update on its own device's trusted rows (`o100`, `o110`)
The pooled check punishes honest updates because clients' data differ. Instead, client i's update is tested on the coordinator's trusted normal rows **of client i's own device** (`own=True`): an honest update, trained on that traffic, lowers the error there (ratio below 1); a poisoned one, trained on attack traffic, raises it. Limit 1.00 (`o100`) or 1.10 (`o110`). Same 153-run design (102 new runs).

| Attack, attackers | Proposed, no check | Pooled check 25% | Own-device check, limit 1.00 |
|---|---|---|---|
| none | 1.00 / 0.010 / 0% | 0.91 / 0.016 / 44% | **1.00 / 0.010 / 0%** |
| label_flip, 3 | 0.01 / 0.017 | 0.91 / 0.026 / 27% | 0.82 / 0.022 / **0%** (attackers rejected 86%) |
| label_flip, 4 | 0.00 / 0.045 | 0.00 / 0.046 | **0.81 / 0.038 / 0%** (attackers rejected 89%) |
| adaptive_gate, 3 | 0.00 / 0.046 | 0.80 / 0.026 / 37% | 0.82 / 0.022 / **0%** (84%) |
| adaptive_gate, 4 | 0.00 / 0.034 | 0.79 / 0.014 / 29% | 0.91 / 0.032 / 0% (88%) |
| targeted_evasion, 3 / scaling, 3 | 0.91 / 0.82 | 0.80 / 0.80 | 0.91 / 0.82 (rejected 99-100%) |

(detection of all attack rows / false-positive rate / honest updates rejected; at 4 attackers label_flip 0.81 and adaptive_gate 0.91.)

- **No honest update was rejected in any of the 17 conditions**, including with no attacker, and the clean model is unchanged (detection 1.00, false positives 1.0%). The pooled check's two weaknesses are gone: no slowdown, and 4 of 9 holds.
- Detection at 1 to 4 attackers is 0.71 to 1.00 in the label-flip and adaptive-gate cases; the 1.00 limit is better than 1.10 for label_flip (0.71 at 3 with 1.10 against 0.82 with 1.00). Poisoned updates are rejected 58-100% of rounds, so a few slip through (label_flip 74-89%).
- The false-positive rate rises a little under attack (2-4% against 1% clean).
- **Stronger assumption**: the coordinator must hold trusted normal rows for every device, and know which device an update came from (here, from the client's registered identity). A client that fakes its device identity would be tested on the wrong rows. These rows are validation rows here, as above.

**Live system: this did not carry over; see `docs/DATA_POISONING_LIVE.md`.**

## Limits
Dataset (not live) model, simulated clients, 3 seeds, 20 rounds, one trusted-set size. Not applied to the grid's other defences or to the classifier. Own-device check: not tried with a smaller trusted set or on the live system.
