# Live trust gate: why honest updates were rejected, and the fix

Open point from `docs/DATA_POISONING_LIVE.md`: in the live 9-participant lab the trust gate rejected 28-30% of honest updates with nobody attacking, and under attack the checks added more, so poisoning was never contained and detection fell (0.22-0.37 against 0.46 with no attacker).

## Cause (measured)
Honest update size grows with the number of rows the agent trains on (one epoch over more rows means more steps): over an 1800 s run, median update norm 0.09 for the device with 1,100 rows, 0.15 for 2,100, 0.46 for 10,000, 0.87 for 30,000 (about rows^0.7). The gate rejects an update more than 2x the median size ("update too large"), so busy devices were rejected although honest: most rejections in a clean run had norm ratios of 2.0-3.8, and a few were the direction test (cosine below 0.1). The gate's limit was calibrated on the dataset, where clients have similar amounts of data.

## Fix (all off by default; enabled with flags)
`--update-rows 1500 --anchor-rows 300 --anchor-own --rank-min 0.3 --anchor-primary`
1. **Cap the rows an update is trained on** (`EdgeAgent.max_update_rows`, `--update-rows 1500`): honest update sizes become comparable across devices. A cheater that ignores the cap is simply an update that is too large, which the gate still catches. Test: `tests/test_update_checks.py`.
2. **Own-device trusted-data check** (`--anchor-rows 300 --anchor-own`, `docs/DATA_POISONING_LIVE.md`).
3. **Rank check** (`--rank-min 0.3`, `docs/CHEATING_PARTICIPANTS.md`): needed once the cap is on, because random noise of honest size no longer trips the size test by accident (cap alone: noise rejected 0%).
4. **`--anchor-primary`**: replaces the direction test (which misfires when several participants are compromised and the median update is bent) by the trusted-data check; the size test stays.

## Study result (live lab, 9 participants, 1800 stream seconds, round every 100 s, 11 rounds, seed 0; `summarise_poison_live9g.py`, `summarise_poison_live9h.py`)
Attacker updates rejected / honest updates rejected / detection of attack rows:

| Attack, compromised | Before: own-device check, no cap | Cap 1500 + own-device check | + rank check + anchor-primary (recommended) |
|---|---|---|---|
| no attacker | - / 30% / 0.48 | - / 1% / 0.52 | - / **0%** / 0.52 |
| sign_flip, 3 | 100% / 5% / 0.55 | 100% / 11% / 0.55 | 100% / 0% / 0.51 |
| sign_flip, 4 | 100% / 25% / 0.57 | 100% / 36% / 0.50 | 100% / 0% / 0.52 |
| scaling, 3 / 4 | 100% / 8% / 0.45-0.51 | 100% / 0% / 0.51-0.52 | not rerun |
| random noise, 3 | 64% / 5% / 0.55 | **0%** / 0% / 0.51 | 100% / 0% / 0.51 |
| random noise, 4 | 50% / 6% / 0.51 | **0%** / 0% / 0.51 | 100% / 0% / 0.52 |
| flip (label-flip poisoning), 3 | 88% / 27% / 0.30 | 100% / 2% / 0.53 | 100% / 0% / 0.53 |
| flip, 4 | 74% / 43% / 0.26 | 100% / 0% / 0.54 | 100% / 0% / 0.54 |
| evade, 3 | 91% / 22% / 0.30 | 100% / 3% / 0.50 | 100% / 0% / 0.51 |
| evade, 4 | 71% / 24% / 0.28 | 100% / 4% / 0.49 | 100% / 0% / 0.50 |

(Cap 1500 against 3000: 1500 was clearly better; with 3000 honest rejections were 1-9% with nobody or a few attackers but 26-32% under flip at 3-4 compromised, and flip detection stayed at 0.25-0.31.) With the recommended settings no honest update was rejected in any of the 9 conditions run (no attacker, and 3 and 4 compromised for four attack types) and every compromised update was rejected.

## 3-hour soak (`experiments_ae/summarise_soak_gate.py`)
Endless lab, 3 stream hours, seed 7, federated, round every 10 minutes (17 rounds), no drift gate, `--min-rows 100`. "flip3" = devices 5, 6 and 8 compromised with the label-flip poisoning agent. A frozen model on the same traffic (no rounds) is the reference.

| Run | Rounds published | Attacker updates rejected | Honest updates rejected | Detection | False positives |
|---|---|---|---|---|---|
| Frozen model (reference) | - | - | - | **0.672** | 1.75% |
| Default settings, nobody attacking | 17 | - | 5/153 (3%) | 0.159 | 2.08% |
| Fixed settings, nobody attacking | 17 | - | 1/153 (1%) | **0.496** | 1.74% |
| Default settings, 3 compromised | 17 | 2/51 (4%) | 2/102 (2%) | 0.086 | 1.76% |
| Fixed settings, 3 compromised | 17 | **50/51 (98%)** | **0/102 (0%)** | **0.492** | 1.70% |

- **Poisoning is contained for 3 hours**: 3 of 9 label-flip poisoners are rejected in 50 of 51 rounds, no honest update is rejected, and detection with the poisoners (0.492) matches the clean run with the fixes (0.496). Without the fixes the same attack takes detection to 0.086.
- **The fixes also reduce the harm of federation itself**: with nobody attacking, detection is 0.496 instead of 0.159 (the contamination described in `docs/FIXES_AFTER_SOAK.md`, section 1, partly goes away because all updates have a comparable size and the trusted rows judge each one). **It is still below the frozen model (0.672)**: rounds that are accepted cost about 18 points of detection in this lab. The drift gate (`docs/FIXES_AFTER_SOAK.md`) is what keeps a model frozen when nothing has changed, and was not used here.
- False positives are 1.7-2.1% in every run.

## Two more seeds (`experiments_ae/summarise_rep.py`, `--profile hardened`)
`python -m live.lab_run ... --profile hardened` now sets the whole recommended group (`--update-rows 1500 --anchor-rows 300 --anchor-own --rank-min 0.3 --anchor-primary --drift-min 0.05`; explicit flags still win). Same 3-hour lab at seeds 1 and 2 (seed 7 above):

| Seed | Default settings, 3 compromised: attackers rejected / honest rejected / detection | Hardened, 3 compromised | Hardened, nobody attacking, drift gate forced open |
|---|---|---|---|
| 1 | 5/51 / 6/102 / **0.094** | gate stayed closed (0 rounds), detection **0.728** | 1/153 honest rejected, detection **0.267** |
| 2 | 0/51 / 16/102 / **0.143** | 1 round ran: attackers 3/3, honest 0/6, detection **0.729** | 0/153 honest rejected, detection **0.375** |
| 7 | 2/51 / 2/102 / **0.086** | 50/51 / 0/102 (gate off) / **0.492** | 1/153 / **0.496** |

- **The poisoning result replicates**: with default settings 3 label-flip poisoners reduce detection to 0.09-0.14 and are rejected in 0-10% of rounds; with the hardened profile detection stays at 0.49-0.73 and every poisoned update that reached the gate was rejected (50/51 at seed 7, 3/3 at seed 2; at seed 1 no round ran).
- **But rounds on unchanged traffic cost detection even with the fixes, and by an amount that varies by seed (0.27-0.50, against 0.67-0.73 frozen).** No honest update is rejected in these runs, so this is not the gate: it is the contamination described in `docs/FIXES_AFTER_SOAK.md`. The drift gate is therefore essential, not optional, and that is why the profile includes it.

## Fixes plus the drift gate (`--drift-min 0.05`; `experiments_ae/summarise_dg.py`)
Same 3-hour lab, same fixes, plus the drift gate: a round runs only if the median agent flags at least 5% of its held-back normal rows. A second set of runs adds a drift in normal traffic (`new_service`, strength 10, at 3,600 s; `docs/DRIFT_ADAPTATION.md`).

| Run | Rounds run / published (of 17) | Attacker updates rejected | Honest updates rejected | Detection | False positives |
|---|---|---|---|---|---|
| Stationary traffic, nobody attacking | 0 / 0 | - | - | **0.672** | 1.75% |
| Stationary traffic, 3 compromised | 0 / 0 | - | - | **0.672** | 1.75% |
| Drift, frozen model | 0 / 0 | - | - | 0.652 | 14.8% |
| Drift, fixes + drift gate, nobody attacking | 7 / 7 | - | 0/63 | 0.286 | 14.2% |
| Drift, fixes + drift gate, 3 compromised | 9 / 9 | **27/27** | **0/54** | 0.286 | 14.3% |

- **On stationary traffic the gate never opens**, so the system is exactly the frozen model (0.672) and poisoning has nothing to act on. That is the recommended default behaviour: it removes the 0.672 to 0.496 cost of accepted rounds seen above.
- **When traffic does drift the gate opens, and the fixes do their job**: all 27 poisoned updates are rejected, none of 117 honest updates are.
- **But federated rounds do not repair the drift.** After the drift false positives stay at 14% (frozen: 14.8%) and detection falls from 0.652 to 0.286 whether or not anyone is attacking. This agrees with `docs/FIXES_AFTER_SOAK.md` ("we have not found a drift that federated learning repairs on this lab"). What does repair a drift is the operator-confirmed local re-baseline in `docs/DRIFT_ADAPTATION.md`, which was not combined with these settings.

So the combination makes federation safe against poisoning and harmless on stationary traffic, but not useful under drift.

## Fixes, drift gate and the operator's re-baseline (`experiments_ae/drift_combo_report.py`, logs `runtime/dr_*.jsonl`)
The drift repair that worked in `docs/DRIFT_ADAPTATION.md` is one operator-confirmed local re-baseline (`--operator-confirm-after 600 --rebaseline local`: 25 minutes after the change every device retrains on the rows the operator confirmed as normal and sets its own threshold). Combined here with the fixes and the drift gate, in the same 3-hour lab with the new-service drift at 3,600 s (re-baseline at 5,100 s). New flag `--hold-rounds-until-rebaseline`: no automatic rounds until the operator's re-baseline has happened. Mean detection / false-positive rate per period (the false-positive rate counts normal rows):

| Run | Before drift | Drift, not yet confirmed (3,600-5,100 s) | After re-baseline, first 35 min | Last hour |
|---|---|---|---|---|
| Frozen model | 0.68 / 1.7% | 0.71 / **19.3%** | 0.71 / 19.0% | 0.58 / 20.7% |
| Fixes + drift gate, no re-baseline | 0.68 / 1.7% | 0.38 / 19.3% | **0.00** / 17.8% | 0.00 / 20.0% |
| Re-baseline only, no federation | 0.65 / 1.5% | 0.73 / 15.9% | 0.74 / **2.1%** | 0.67 / 1.5% |
| Fixes + gate + re-baseline | 0.65 / 1.5% | 0.39 / 15.9% | 0.76 / 2.0% | 0.72 / 1.7% |
| **Fixes + gate + re-baseline, rounds held until re-baseline** | 0.65 / 1.5% | **0.73** / 16.0% | 0.74 / 2.1% | 0.68 / 1.5% |
| Same, with devices 5, 6, 8 compromised (label-flip) | 0.68 / 1.7% | 0.71 / 18.0% | 0.79 / 2.1% | 0.76 / 1.7% |
| Fixes + gate + re-baseline, rounds allowed, 3 compromised | 0.68 / 1.6% | 0.38 / 18.1% | 0.79 / 2.1% | 0.74 / 1.8% |

- **The re-baseline is what repairs the drift**: false positives fall from 19-21% to about 2% and detection stays at or above the frozen model's, with or without the fixes.
- **Automatic rounds between the drift and the confirmation do harm**: detection drops to 0.38 in that period (to 0.00 afterwards if nobody re-baselines). Holding rounds until the operator acts avoids that entirely (0.73 in the same period, the frozen level) and is the recommended combination. The re-baseline also recovers a run that did allow rounds (0.76 afterwards), so the hold costs nothing later.
- **Poisoning**: in the run that allowed rounds, 2 rounds ran after the drift and all 6 poisoned updates were rejected, 0 of 12 honest ones. In the hold run no round ran at all after the re-baseline (the local models were adapted, so the gate stayed closed), so the poisoners had nothing to act on and the poisoning check was not exercised there. Detection with the poisoners is the same as without.
- **Not shown**: drifts of other kinds (timing drift B was not repaired by the re-baseline at the time; it has since been, see "Timing drift: the buffer was too short" in `docs/DRIFT_ADAPTATION.md`, but not together with these fixes), a real operator (the lab's ground truth stands in for them), more than one seed.

## Safeguards on by default: the 24-hour check (not passed)
(Rounds are now off by default, see the next section; the guarded runs in this section need `--allow-rounds` to reproduce.) Since this change every `--federate` run and the live page get the safeguards above (`live/safeguards.py`); `--no-safeguards` (page: "off") restores the old behaviour. **Commands written before this change, here and in other docs, need `--no-safeguards` to reproduce their unguarded results.** The sections above describe the flags as they were when measured, off by default.

The bar set for this step was that a 24-hour federated run stays close to the frozen model. It does not. Endless lab, speed 20 (so 24 stream hours is accelerated, not a real day), round every 600 s, `--min-rows 100`, seed 7. Detection / false-positive rate over the whole run:

| Run | Rounds published (of 143) | Detection | False positives |
|---|---|---|---|
| Frozen model | 0 | **0.689** | 2.35% |
| Safeguards on | 1 | 0.576 | 2.14% |
| Safeguards on, devices 5, 6, 8 label-flip | 1 (all three rejected) | 0.568 | 2.12% |
| Safeguards off | not counted here (model version 144) | **0.026** | 2.81% |
| Safeguards on, `--threshold-policy fixed` | 1 | 0.612 | 2.32% |
| Same, devices 5, 6, 8 label-flip | 1 (all three rejected) | 0.610 | 2.31% |

- The safeguards prevent the collapse, but one round in 143 passed the drift gate (the 65th check, about 10.8 stream hours in; its 5% limit is close to what unchanged traffic reaches) and detection was lower afterwards (down to 0.43 in one 3-hour block).
- Holding the threshold fixed recovers only a few points here, so on unchanged traffic most of the loss comes from the new weights.

6 stream hours with a `new_service` drift (strength 10, at 3,600 s), two seeds (7 / 1):

| Run | Detection | False positives |
|---|---|---|
| Frozen model | 0.678 / 0.642 | 24.0% / 25.2% |
| Safeguards on | **0.168 / 0.149** | 21.1% / 21.4% |
| Safeguards on, `--retention-min 0.9` | 0.169 / 0.149 | 21.5% / 21.4% |
| Safeguards on, `--threshold-policy fixed` | 0.578 / 0.510 | 23.8% / 24.9% |

- Under drift most of the loss comes from the voted threshold, which went to its ceiling (2x the validated value). Holding it fixed recovers most detection, but the result is still below the frozen model and false alarms are no better than frozen.
- The retention guard made no material difference.
- **In none of these runs did live rounds do better than not learning.** What repaired this drift in earlier measurements is the operator-confirmed local re-baseline, with rounds held until then (section above, 3 hours, one seed). Holding rounds by default has not been decided or tested over 24 hours.

## Rounds are off; a confirmation retrains locally
Guarded federated runs now **run no round**. If the operator confirms the traffic as normal (`--operator-confirm-after`) and no other profile or re-baseline is given, they use the drift-repair local re-baseline instead. `--allow-rounds` (or `--no-safeguards`) turns rounds back on and is needed to reproduce the guarded results above and the hardened runs earlier on this page; `--allow-rounds --hold-rounds-until-rebaseline` gives the earlier held-until-re-baseline runs. On the live page, "on" runs no round; there is no local re-baseline on the page yet. Checked after the change: `--federate --operator-confirm-after 600` with the drift, seed 7, 6 hours, gives exactly the counts of the re-baseline-only run (no round, detection 0.824, false positives 6.3%).

The measurements behind this (made when rounds were still allowed after a confirmation, which is the last row of each group):

Same lab, speed 20. Drift runs: `new_service` strength 10 at 3,600 s, confirmation 600 s later, local re-baseline at 5,100 s (`--profile drift-repair --operator-confirm-after 600`). The operator is simulated from the lab's ground truth and makes no mistakes. Detection / false positives over the whole run, and detection / false positives after 5,100 s:

| Run | Seed, hours | Rounds published | Whole run | After 5,100 s |
|---|---|---|---|---|
| Unchanged traffic, frozen | 7, 24 | 0 | 0.689 / 2.35% | - |
| Unchanged traffic, federated, no confirmation | 7, 24 | 0 | **0.689 / 2.35%** (same counts) | - |
| Drift, frozen | 7, 24 | 0 | 0.692 / 27.5% | 0.695 / 28.3% |
| Drift, confirmed re-baseline, no federation | 7, 24 | 0 | **0.865 / 5.5%** | 0.879 / 5.2% |
| Drift, confirmed re-baseline, then rounds allowed | 7, 24 | 29 | **0.088** / 4.6% | **0.054** / 4.2% |
| Drift, frozen | 7 / 1, 6 | 0 | 0.678 / 24.0%; 0.642 / 25.2% | 0.688 / 26.8%; 0.632 / 28.7% |
| Drift, confirmed re-baseline, no federation | 7 / 1, 6 | 0 | 0.824 / 6.3%; 0.826 / 4.8% | 0.879 / 5.0%; 0.865 / 3.0% |
| Drift, confirmed re-baseline, then rounds allowed | 7 / 1, 6 | 23 / 0 | 0.183 / 10.7%; 0.826 / 4.8% | 0.042 / 10.5%; 0.865 / 3.0% |

- Without a confirmation the federated run is the frozen model. This holds by construction: no round runs.
- The confirmed local re-baseline repairs this drift and stays repaired for 24 hours at one seed.
- **Allowing rounds after the confirmation destroys that repair** (seed 7, both lengths: detection about 5% afterwards). At seed 1 (6 hours) the drift gate never opened, so the run is identical to no federation; this is luck of the gate, not safety.
- So one confirmation must not open the way for later rounds. In no run on this page did a live round improve on not running it. Rounds therefore stay off after the re-baseline.
- Consequence: live federated learning does not change a device that has its own data. Its measured benefit is for a new site with no data of its own (`docs/FEDERATION_BENEFIT.md`).

## Limits
Simulated lab, one seed, one 3-hour run per cell; the compromised devices were 5, 6 and 8 only, label-flip only (the 1800 s study covers four attack types with 3-4 compromised). The trusted rows per device and the rank threshold (0.3) are assumptions of the deployment; low-rank noise would still pass the rank check. The settings are not the default: they must be enabled with the flags above. Federation with the fixes is still worse than a frozen model when normal traffic does not change.
