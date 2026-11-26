# Fixes after the 24-hour soak

The soak showed that live federated rounds destroyed detection (about 2%, against about 66% for a frozen model). This page says what the cause was, what was added, what each fix measured, and what is still open. Everything is additive and off by default except where noted. All numbers are from the simulated lab (seed 7) unless stated, so they show how the pipeline behaves, not how it would behave on real devices.

Later change: federated runs now get safeguards by default, so the commands behind this page need `--no-safeguards` to reproduce it (`docs/GATE_FIX.md`, last section).

## 1. Why live federation hurt detection (found by experiment)

The earlier guess ("the threshold vote drags the threshold down") was wrong. Four 3-hour runs of the endless lab (round every 10 minutes, same traffic):

| Run | What changed | Mean detection | False positives |
|---|---|---|---|
| Frozen model (control) | no rounds | 66.5% | 1.7% |
| Federated, as before | | falls to 0.2% by the end | 1.8% |
| Federated, threshold held fixed | the threshold cannot drift | falls to 0% | 1.6% |
| Federated, training only on rows the lab knows are normal (diagnostic) | no attack row can enter training | stays at 56 to 63% | 2.2% |

So the threshold is not the cause. The cause is **contamination**: attack traffic the detector misses (low-rate attacks, the first seconds of an attack before the vote fires, the tail after it) is treated as normal, goes into the local training set, and each round teaches the model that this traffic is fine. Within a few rounds it stops flagging the attacks it used to catch. A model that retrains on its own "normal" label cannot recover from this without outside help.

## 2. What was added

| Safeguard | Where | What it does | Result |
|---|---|---|---|
| Drift gate | `LiveFederation.drift_min`, `EdgeAgent.drift_rate` | A round runs only if the running model already flags at least 5% of the held-back normal rows (median over agents), i.e. normal traffic has really changed. | On stationary traffic every round is skipped, so the system behaves exactly like the frozen model (the numbers are identical). The harm is gone. |
| Attack-retention guard | `Coordinator.retention_min`, `EdgeAgent.error_stats` | Each agent reports how the candidate model scores the rows that raised alerts, against the current model. If the median ratio is below 0.9, the round is dropped. | Stops the slide after a few rounds. Not enough on its own: in a 70-minute run it let three damaging rounds through first (mean detection 42% against 66%). |
| Trusted-data check | `Coordinator.set_anchor` | The coordinator keeps a small set of trusted normal rows (300 per device here). An update that raises the error on them by more than 25% is rejected, however many other participants are honest. | See section 3. |
| Confirmation delay | `ae_lab_calm` model, `EdgeAgent.confirm_s` | An alert is raised only after the vote has stayed positive for D seconds, D chosen per device on validation data. | See section 4. |
| Experiment switches | `lab_run.py` flags | `--threshold-policy fixed`, `--oracle-clean`, `--drift-at/--drift-gain/--drift-size`, `--drift-min`, `--retention-min`, `--anchor-rows`, `--anchor-primary` | Used for the runs on this page. |

Tried and dropped: training only on rows with a very low error ("confident normal" rows). It removes the noisy devices from every round, so the voted threshold is computed from quiet devices only and collapses to its floor.

### Does federation help when normal traffic really changes?

Not shown. A run where normal packet sizes were multiplied by 4 after one hour raised false positives from 1.5% to 7.7% for a frozen model, and detection was unchanged. The plain federated run got worse after the change (detection 8%, false positives 8.6%). The drift gate never opened in the gated run (the median agent flagged under 5% of its rows), so it matched the frozen model. **That test was too mild; see `docs/DRIFT_ADAPTATION.md` for drifts that do hurt and what repairs them (an operator-confirmed re-baseline, done locally; not federation).** **We have not found a drift that federated learning repairs on this lab.** What is established: federation no longer does harm when gated.

## 3. Cheating participants, with the trusted-data check

Study of 5 participants, 600 stream seconds, a round every 100 s (`artifacts/results_lab/poison_live*.json`). Share of cheating updates rejected, and share of honest updates rejected:

| Cheat | Cheaters | Before: cheater rejected / honest rejected | Trusted-data check as the main test: cheater rejected / honest rejected |
|---|---|---|---|
| Sign flip | 1 / 2 / 3 | 80% / 40% / (honest rejected, FPR 35%) | 100% / 100% / 100%, honest 0% |
| Scaling (10x) | 1 / 2 / 3 | 100% / partly / detection 39% | 100% / 100% / 100%, honest 0% |
| Random noise | 1 / 2 / 3 | 10 to 20% | 20% / 10% / 20%, honest 0% |
| Evade (learn attacks as normal) | 1 / 2 / 3 | 80% / 0% / n/a | 80% / 0% (honest 38% wrongly rejected) / 67% (honest 14% wrongly rejected) |

With no cheater the gate wrongly rejected an honest update in 8% of rounds before, and in 4% with the trusted-data check. The check works because it does not depend on the other participants: sign flip and scaling are caught even when three of five are compromised. It does **not** catch random noise or "evade" updates, because those do not raise the error on normal data. The coordinator must hold a trusted set of normal rows, as a validation set normally is; that is an assumption, and the rows never leave the coordinator.

## 4. False alerts on noisy devices

`python -m experiments_ae.lab_false_alerts` picks, for each device, the smallest confirmation delay that keeps false alerts at or under 6 per hour on the validation split, then measures the test split.

| | Before | After |
|---|---|---|
| False alerts per device per hour (test, mean of 9 devices) | 15.4 | 0 |
| Devices that needed a delay | | thermostat-like device 1 (5 s), baby monitor device 4 (10 s); the other seven needed none |
| Detection, share of attack rows alerted (mean) | 70.0% | 62.4% |

The device with the worst problem (126 false alerts per hour) dropped to 0 on test, and the budget chosen on validation held on the test split. The cost shows as lost attack rows: device 4 went from 72% to 29% of attack rows, because a 10 s delay eats a large part of a 15 to 40 s attack. The row count overstates the loss: measured per attack (`docs/CONFIRMATION_DELAY.md`), the delay costs 7 of 180 attacks noticed (75.0% to 71.1%), 6 of them on device 4, and adds the delay to the time to the first alert. The tuned model is a copy in `artifacts/ae_lab_calm`; the original model is unchanged.

## 5. A model trained elsewhere does not work; how much local data does a new network need?

On the container capture, a model trained on the simulated lab flags 97.6% of normal traffic. Training on the container lab's own normal traffic (`python -m experiments_ae.onboarding`):

| Own normal traffic per device | Rows (3 devices) | AUC | Detection | False positives |
|---|---|---|---|---|
| about 0.4 minute | 1,221 | 0.980 | 69.5% | 0.0% |
| about 0.8 minute | 2,442 | 0.986 | 61.6% | 0.0% |
| about 2 minutes | 6,107 | 0.976 | 76.8% | 0.7% |
| about 4 minutes | 12,216 | 0.954 | 68.6% | 0.8% |
| about 8 minutes (all) | 24,434 | 0.975 | 76.2% | 1.1% |

On this small lab a few minutes of normal traffic is enough; more data did not clearly help. The container test window holds only a few normal rows per device, so the false-positive rates are imprecise and the differences between rows are within noise.

## 6. Explanations

`python -m experiments_ae.explain_stability`: the "most unusual features" shown with an alert (top 5 by reconstruction error) on the lab test split.

| Check | Overlap (1.0 = identical) |
|---|---|
| Rows inside one attack window against that window's consensus | 0.83 |
| Same attack type, different windows, same device | 0.84 |
| Different attack types, same device | 0.46 |

The explanation is repeatable and does depend on the attack type. Limits: the original and a federated model were not compared (the federated model was not usable), and about 72% of the top-5 slots are "weight" features (packet-count statistics), so most alerts read "unusual amount of traffic".

## 7. Still open

- **Low-rate attacks** (junk, scans, UDP-plain, stealth): the autoencoder alone still misses most of them, but the endpoint-novelty second signal added later catches them (`docs/LOW_RATE_ATTACKS.md`; on the larger container lab, `docs/DOCKER_BIG.md`, the autoencoder noticed every 5%-rate attack and novelty 79%). What stays unsolved is an attacker who stays inside endpoints the device already uses; no data I can generate shows it.
- **Random-noise and "evade" cheaters** were rarely rejected (10 to 20% and 0 to 80%). Now rejected in every round of the study by two added checks (update rank share, attack replay), with no honest update wrongly rejected: see `docs/CHEATING_PARTICIPANTS.md` for the results and the assumptions (the coordinator must hold known attack rows; low-rank noise would pass).
- **Real devices** (on hold). The container lab has since been extended to 8 devices, 3 captures of ~54 minutes: see `docs/DOCKER_BIG.md` (a minute or two of own traffic suffices; detection there is likely too easy).
- **Data poisoning of the dataset model** (3 of 9 clients): a coordinator trusted-data check recovers detection from about 0 to 0.8-0.9 at 3 and 4 of 9 with no honest update rejected, when each update is tested on its own device's trusted rows (the pooled version rejected 27-44% of honest updates and failed at 4 of 9); needs trusted normal rows per device; simulated dataset model only. In the live system the same check helps against label-flip poisoning (attackers rejected 50-91% against 9-51%) but not against "evade", and detection was not restored (`docs/DATA_POISONING_LIVE.md`); the cause was the gate rejecting busy devices' honest updates for size, fixed with a row cap, the rank check and anchor-primary: no honest update rejected, all compromised updates rejected, detection back to the no-attacker level in a 9-participant, 3-4 compromised lab study (`docs/GATE_FIX.md`); in a 3-hour soak 3 label-flip poisoners were rejected in 50 of 51 rounds with no honest update rejected, and detection stayed at 0.49 (0.09 without the fixes; a frozen model gets 0.67). With the drift gate added the system equals the frozen model on stationary traffic (0.672, rounds never run); under drift the gate opens, poisoners are rejected 27/27, but rounds still do not repair the drift (detection 0.29, false positives 14%). Combined with the operator's local re-baseline and rounds held until it happens, the drift is repaired (false positives 19% to 2.1%, detection 0.74 against 0.71 frozen; `docs/GATE_FIX.md`). See `docs/DATA_POISONING_AE.md`.
- **Gains from federation under real drift** are unproven (section 2). A different test, many sites with little data each, does show a gain: see `docs/FEDERATION_BENEFIT.md`. A site with no data of its own gains a lot from a federated model when sites differ (AUC +0.08 to +0.09); a site with its own few minutes gains +0.008 when sites are alike and does no better, or worse, than training alone when they differ. The voted threshold is the practical gain (false positives about 10% against 45%).

