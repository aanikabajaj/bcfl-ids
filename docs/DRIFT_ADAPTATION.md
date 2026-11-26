# Can anything repair a lasting change in normal behaviour?

Problem: earlier drift tests (packet counts, packet sizes) did not hurt a frozen model, so there was nothing for federation to repair. This page uses drifts that do hurt, and tests what repairs them. All runs are the simulated lab, 9 devices, 4 hours, drift at hour 1, seed 7; one run per setting (no repeats), so differences of a few points are within noise.

**Read first:** the sections are in the order the work was done. Re-baseline numbers measured before "Correction: the training buffer held missed attacks" (near the end) used a flawed training buffer; "Re-run with the corrected buffer" replaces them. Every "timing drift is not repaired" below is replaced by "Timing drift: the buffer was too short".

## The drifts

A drift is a lasting change in what a device does normally, the kind a firmware update or a new way of using it causes. Attacks are unchanged. Each was first checked on a frozen model (share of normal packets flagged after warm-up, whole fleet): no drift 2.2%.

| Drift | What changes | Frozen model afterwards |
|---|---|---|
| A: new service | a new periodic conversation with a server the device never used (a request and reply every 0.2 s) | 20% of normal windows alerted, for the rest of the run |
| B: timing | everything the device does runs 6x faster (shorter timers) | 9% to 18% |
| C: new service, 4x stronger (every 0.05 s) | as A | 45% to 50% |

Drifts that did not hurt a frozen model were dropped: more media streaming, and 2x to 5x more packets or larger packets (see `docs/FIXES_AFTER_SOAK.md`).

## What was tried

| Setup | What it does |
|---|---|
| Frozen | no change (control) |
| Plain live federation | rounds every 10 minutes on whatever the agents see as normal |
| Gated live federation | rounds only when drift is detected, with the attack-retention guard and the trusted-data check (`docs/FIXES_AFTER_SOAK.md`) |
| Gated + operator confirmation | as above, but from 10 minutes after the change, the rows the operator confirms as normal are used for training even if the detector alerted on them (here, the lab's ground truth stands in for the operator) |
| Re-baseline, local | once, 25 minutes after the change, every device trains on the confirmed normal rows from the last 15 minutes and sets its own threshold; nothing is shared |
| Re-baseline, federated | the same, but the devices' updates are averaged into one model with a threshold from their own confirmed rows, and installed on every device |

## Results (mean over the period; detection of attack rows / false positive rate)

| Drift | Setup | Hours 2 to 3 | Hours 3 to 4 |
|---|---|---|---|
| A | Frozen | 0.57 / 20% | 0.76 / 21% |
| A | Plain live federation | 0.00 / 0% | 0.00 / 3% |
| A | Gated live federation | 0.58 / 21% (never updated) | 0.74 / 20% |
| A | Gated + confirmation, live rounds | 0.00 / 0% | 0.00 / 0% |
| A | **Re-baseline, local** | **0.72 / 2%** | **0.79 / 2%** |
| A | Re-baseline, federated | 0.51 / 2% | 0.68 / 2% |
| C | Frozen | 0.82 / 49% | 0.66 / 45% |
| C | Gated + confirmation, live rounds | 0.82 / 48% (never updated) | 0.66 / 46% |
| C | **Re-baseline, local** | **0.82 / 1%** | **0.83 / 1%** |
| C | Re-baseline, federated | 0.80 / 2% | 0.75 / 4% |
| B | Frozen | 0.47 / 10% | 0.42 / 18% |
| B | Plain live federation | 0.04 / 4% | 0.04 / 6% |
| B | Gated + confirmation, live rounds | 0.01 / 2% | 0.03 / 2% |
| B | Re-baseline, local | 0.71 / 30% | 0.69 / 35% |
| B | Re-baseline, federated | 0.33 / 6% | 0.31 / 7% |

## What this shows

1. **A lasting change of the "new service" kind can be repaired, by one operator-confirmed re-baseline.** False positives fall from 20% to 2% (drift A) and from 45% to 1% (drift C) while detection of attacks stays at or above the frozen model's. Doing it locally, device by device, is as good or better than averaging the devices into one model.
2. **Federation did not repair any drift.** The federated re-baseline fixed the false positives but lost some detection (down to 0.51 against 0.72 for local in drift A), because one averaged model has to fit nine different device types. So the question "is there a drift federation repairs" has the answer: **a drift can be repaired, but local re-baselining does it at least as well, so federation is not what repairs it.**
3. **Automatic live rounds do not work, in any form I built.** Plain rounds destroy detection (0% to 4%): attack traffic the detector misses is learned as normal. With the gate and guards, the rounds either never ran (the drift gate looks at the median device, and only some devices drift) or ran and pushed the threshold up to its limit, which also removes detection. The guards, designed for stationary traffic, treat the new normal as suspicious: the attack-retention guard rejects a model that stops alerting on the new rows, and the trusted-data check rejects one that moves away from old normal. I fixed one such conflict (confirmed normal rows no longer count as attack evidence) and it was not enough.
4. **The timing drift (B) was not repaired by anything.** Re-baselining locally restored detection (0.71) but false positives rose to 30% to 35%, worse than the frozen model; the federated version had 6% to 7% false positives but only 0.31 to 0.33 detection. I did not find out why the local thresholds came out too low.
5. **A confirmation is what makes adaptation possible at all.** Rows that raise alerts are quarantined and never learned from, so without a person (or another trusted signal) saying that the new behaviour is normal, a detector cannot adapt on its own.

**Later: combined with the poisoning fixes and the drift gate (`docs/GATE_FIX.md`).** With rounds held until the operator's re-baseline (`--hold-rounds-until-rebaseline`), the same drift A gave detection 0.73 while unconfirmed and 0.74 / 2.1% false positives after the re-baseline (frozen: 0.71 / 19%); allowing automatic rounds in the unconfirmed period cut detection to 0.38 there, and with no re-baseline to 0.00.

**Timing drift (B), looked at again.** Cause of the 30% false positives after the local re-baseline: the threshold comes from the 15% "validation" rows, which are random neighbours of the training rows (the extractor's statistics change slowly), so their error is far below that of the next stretch of time; for several devices the new threshold was 0.002-0.09 against the original 1.005. Holding out the last fifth of the confirmed rows in time order (`--rebaseline-block-val`) raised the thresholds and cut the false positives from 28% to 20% (detection 0.77 to 0.51; frozen: 9% / 0.47), and left drift A as good as before (2.7% / 1.0%, 0.80 / 0.67). Raising the quantile or multiplying the threshold (`--rebaseline-q`, `--rebaseline-margin`) only traded one for the other: 99.9th percentile gave 0.6% false positives and 0.04 detection, the 99th percentile times 4 gave 10% and 0.14. No setting gave both. **Timing drift stays unrepaired.**

**Timing drift (B), second attempt: blocked cross-fit (`--rebaseline-crossfit`).** New diagnostic in the re-baseline output (`block_q99`): within one device's confirmed rows the 99th-percentile error of the re-trained model differs 10x to 100x between consecutive time blocks (device 5: 0.089, 0.026, 0.13, 0.012, 0.005; device 6: 0.006 up to 0.795). Normal traffic at 6x speed is bursty, so a threshold from any single block (random or last-in-time) is arbitrary, which is why single-block settings landed on false positives of 20% to 28% for some devices (5, 7, 8) and none for others. Fix tried: cut the confirmed rows into 5 time blocks, score each block with a model trained on the other four, take the threshold from the pooled out-of-sample errors, and install a model trained on all rows. Mean over the period, seed 7, one run each:

| Setup | B (timing), 2-3 h det / FP | A (new service), 2-3 h det / FP |
|---|---|---|
| Frozen | 0.47 / 8.9% | 0.71 / 19% |
| Local, random validation rows | 0.77 / 27.7% | 0.79 / 2% |
| Local, last-fifth block | 0.51 / 19.7% | 0.67 / 1.0% |
| Cross-fit, q 0.95 | 0.78 / 31% | 0.72 / 4.4% |
| Cross-fit, q 0.97 | 0.65 / 21.6% | 0.64 / 1.4% |
| **Cross-fit, q 0.99** | **0.43 / 2.5%** | 0.46 / 0.6% |
| Cross-fit, q 0.999 | 0.11 / 0% | not run |

Result: **the false positives of the timing drift are fixed** (8.9% frozen, 20-28% before, 2.5% with q 0.99, close to the no-drift level of 1.4-2.2%), but not the detection: 0.43 is about the frozen model's 0.47 (not the 0.66 before the drift), and the same setting costs drift A detection (0.46 against 0.67-0.80). The false-positive rate in B jumps from 2.5% to 21% between q 0.99 and q 0.97, so about 3% of the normal rows (bursts) are far above the rest; the quantile that suits B (0.99) is too strict for A, and the one that suits A (0.97) is a failure for B. The high-detection rows for B (0.65-0.78) are inflated by the false alerts. **Timing drift is therefore partly repaired: the false-positive half, not the detection half.** Not yet tried: a per-device quantile chosen from the out-of-sample errors; whether the lost detection under 6x faster normal traffic is a limit of the features (fast normal traffic looks like attack rate) was not tested.

**Timing drift (B), third attempt: per-device quantile (`--rebaseline-crossfit --rebaseline-adaptive`).** Per device the cross-fit thresholds showed the cause of the dilemma: in B, devices 5, 6, 7 and 8 have a heavy tail (the 99th-percentile out-of-sample error is 4.5x to 9x the 97th), in A the same devices rise only 1.6x to 2.2x. Rule: use the 97th percentile, unless the 99th is more than 3x the 97th (bursty device), then the 99th (`--rebaseline-q-lo 0.97 --rebaseline-q 0.99 --rebaseline-tail-ratio 3`). Chosen after looking at seed 7 (the tail ratio of 3 was read off those runs), then run on seed 1, which it had not seen. Hours 2-3, detection / false positives:

| Seed | Drift | Frozen | Adaptive cross-fit |
|---|---|---|---|
| 7 | B timing | 0.47 / 8.9% | 0.46 / 3.1% |
| 7 | A new service | 0.71 / 19% | 0.66 / 1.3% |
| 1 | B timing | 0.37 / 11.0% | 0.64 / 11.0% |
| 1 | A new service | 0.77 / 21% | 0.76 / 1.2% |

Never worse than the frozen model, and the new-service drift is repaired on both seeds as before. Timing drift: one seed shows the false positives cut (8.9% to 3.1%) at equal detection, the other shows detection up (0.37 to 0.64) at equal false positives (11%). **Not repaired in the sense of a clean result:** neither seed gets both (low false positives and the pre-drift detection of about 0.65), and the tail ratio was tuned on seed 7. Two seeds, one run each.

**Timing drift (B) on five seeds: no reliable gain.** Seeds 2, 3, 4 added (seed 7 was used for tuning, seed 1 the first fresh check). Hours 2-3, detection / false positives, frozen against adaptive cross-fit:

| Seed | Frozen | Adaptive |
|---|---|---|
| 7 | 0.47 / 8.9% | 0.46 / 3.1% |
| 1 | 0.37 / 11.0% | 0.64 / 11.0% |
| 2 | 0.53 / 9.9% | 0.53 / 10.4% |
| 3 | 0.61 / 9.5% | 0.52 / 25.7% |
| 4 | 0.34 / 10.6% | 0.19 / 5.6% |
| mean | 0.46 / 10.0% | 0.47 / 11.2% |

The two good seeds do not repeat: seed 2 is unchanged, seed 3 is worse on both counts, seed 4 trades half the false positives for half the detection. On average the rule does nothing for timing drift. **The earlier reading ("never worse than frozen", one seed with fewer false positives, one with more detection) was wrong beyond those two seeds. Timing drift is not repaired, and `--rebaseline-adaptive` should not be recommended for it.** For new-service drift the rule was checked on seeds 7 and 1 only. Pre-drift detection ranges 0.60-0.79 by seed, so the 0.65 used above as "the target" is itself seed-dependent.

**New-service drift (A) on five seeds: holds.** Seeds 2, 3, 4 added to 7 and 1 (adaptive cross-fit, operator re-baseline, no rounds). Hours 2-3, detection / false positives:

| Seed | Frozen | Adaptive |
|---|---|---|
| 7 | 0.71 / 19% | 0.66 / 1.3% |
| 1 | 0.77 / 21% | 0.76 / 1.2% |
| 2 | 0.69 / 19.9% | 0.78 / 1.1% |
| 3 | 0.72 / 21.1% | 0.66 / 0.8% |
| 4 | 0.76 / 21.4% | 0.64 / 1.2% |
| mean | 0.73 / 20.5% | 0.70 / 1.1% |

False positives fall to about 1% on every seed (from about 20%), and mean detection is 3 points lower than the frozen model's (range -12 to +9 points). The first 35 minutes after the re-baseline are less steady: seed 4 had detection 0.38 there (frozen 0.62) before recovering to 0.64. The "operator" is still the lab's ground truth.

**New-service drift (A) with a late operator.** The operator confirms 30 or 60 minutes after the change instead of 10 (`--operator-confirm-after 1800 / 3600`); the re-baseline runs 15 minutes after the confirmation (so at 45 and 75 minutes after the drift), with the adaptive cross-fit. 4.5 stream hours, seeds 1, 2, 3, drift at 1 h, no rounds. Mean of 3 seeds, detection / false positives (the frozen model has no operator; its periods use the 10-minute delay's times):

| Period | Frozen | Operator at 30 min | Operator at 60 min |
|---|---|---|---|
| Drift until re-baseline | 0.74 / 17.3% | 0.75 / 17.4% | 0.77 / 17.9% |
| First 35 min after re-baseline | 0.74 / 19.8% | 0.76 / 1.3% | 0.70 / 1.7% |
| After that, to the end | 0.70 / 21.4% | 0.72 / 1.4% | 0.72 / 1.8% |

Per seed, the false positives after the re-baseline are 0.5% to 2.8% in all six runs, and detection after is 0.60 to 0.81 (lowest: seed 3 at 60 min, 0.60 in the first 35 minutes). So a late operator costs time, not quality: until the re-baseline the system behaves like the frozen model, with about 17% false positives (45 to 75 minutes of them), and the same repair applies afterwards. Rounds are held (`--hold-rounds-until-rebaseline` was not needed since no rounds run here). Still the lab's ground truth as "operator", so confirmed rows are clean; a late and sloppy operator (some attack rows labelled normal) was not tested.

**New-service drift (A) with an operator that mislabels attacks (`--operator-miss p`).** Each 60 s stretch of attack traffic is confirmed as normal with probability p (decided once per device and stretch, so usually a whole attack window), from 10 minutes after the drift. Only the confirmed training rows change; scoring uses the true labels. Adaptive cross-fit re-baseline, 3 h, seeds 1, 2, 3, mean of the 3, detection / false positives:

| Period | Frozen | Operator exact | Misses 10% | Misses 30% |
|---|---|---|---|---|
| Before the drift | 0.70 / 2.2% | 0.70 / 2.2% | 0.70 / 2.2% | 0.70 / 2.2% |
| Drift, unconfirmed (to 85 min) | 0.79 / 14.1% | 0.74 / 16.3% | 0.77 / 17.8% | 0.77 / 17.7% |
| 85 to 120 min | 0.76 / 19.3% | 0.78 / 0.8% | 0.75 / 0.8% | 0.65 / 0.8% |
| 2 to 3 h | 0.72 / 20.8% | 0.71 / 1.0% | 0.71 / 0.9% | 0.66 / 0.9% |

- **False positives are unaffected** by mislabelled attacks (0.8% to 1.0% in all runs): the repair of the normal traffic holds.
- **Detection:** no loss at 10% missed (0.71 both hours). At 30% missed it falls by 5 to 6 points on average (0.66 against 0.71), and unevenly: seed 3 went to 0.42 in the first 35 minutes and 0.54 later (exact operator: 0.67 / 0.65), seeds 1 and 2 lost 2 to 8 points. The mechanism is the expected one: attack rows labelled normal are trained on and the threshold is raised over them.
- Run-to-run noise on the "before drift" row is about 0.04 for single seeds (same settings, same seed, different run), so differences under about 5 points on one seed are not meaningful; the 30% loss is on the edge of that.
- Not tested: mislabelling concentrated on one attack type, row-level mislabelling, a delayed and mislabelling operator together, and whether a trusted-data check on the confirmed rows would reduce the loss.

**New-service drift (A) with a delayed operator that also mislabels 30% of attacks.** Operator confirms 30 or 60 minutes after the change (re-baseline 15 minutes later), `--operator-miss 0.3`, adaptive cross-fit, 4.5 h, seeds 1, 2, 3. Mean of 3, detection / false positives (frozen model over the same periods: 0.74 / 17.3%, 0.74 / 19.8%, 0.70 / 21.4%):

| Operator | Until re-baseline | First 35 min after | After that |
|---|---|---|---|
| 30 min, exact | 0.75 / 17.4% | 0.76 / 1.3% | 0.72 / 1.4% |
| **30 min, misses 30%** | 0.75 / 18.8% | **0.60** / 1.3% | **0.55** / 1.4% |
| 60 min, exact | 0.77 / 17.9% | 0.70 / 1.7% | 0.72 / 1.8% |
| **60 min, misses 30%** | 0.76 / 18.9% | **0.62** / 1.7% | **0.63** / 1.9% |

- False positives are repaired as before (1.3% to 1.9%), but **detection falls 8 to 17 points below the exact operator and 7 to 15 points below the frozen model** (late operator at 30 min: 0.55 against 0.72 and 0.70). Every one of the six runs is below its exact-operator counterpart in the last period (by 5 to 21 points), so this is more than the 4-point run-to-run noise.
- It is worse than the mislabelling operator at the normal delay (0.66 against 0.71, previous section). A likely reason, not measured: with a late operator there are more attack windows among the confirmed rows (the confirmed period is longer in total only when the delay is, and the 15-minute training window then holds a different mix); I did not isolate it.
- Reading: the repair trades the frozen model's false positives (about 20%) for a detection loss of 10 to 15 points when the operator is both late and wrong about 30% of attacks. Whether that trade is acceptable depends on the cost of false alerts against missed attacks; a check on the confirmed rows (trusted-data check, or dropping confirmed rows the old model scores far above threshold) would be the first thing to try, and was not tested.

**A check on the confirmed rows (`--rebaseline-drop-k`): did not help.** Before the re-baseline trains, drop the confirmed rows that the current model scores above k times its threshold (idea: new harmless behaviour sits moderately above it, wrongly confirmed attack rows far above). Operator at 30 min, seeds 1, 2, 3, 4.5 h, adaptive cross-fit, mean detection / false positives:

| Setup | Until re-baseline | First 35 min after | After that |
|---|---|---|---|
| Exact operator, no check | 0.75 / 17.4% | 0.76 / 1.3% | 0.72 / 1.4% |
| Misses 30%, no check | 0.75 / 18.8% | 0.60 / 1.3% | 0.55 / 1.4% |
| Misses 30%, k = 5 | 0.77 / 18.3% | 0.54 / 3.6% | 0.49 / 4.2% |
| Misses 30%, k = 20 | 0.75 / 18.3% | 0.60 / 1.2% | 0.56 / 1.3% |
| Exact operator, k = 20 | 0.76 / 18.2% | 0.76 / 1.3% | 0.72 / 1.4% |

- **k = 20 dropped no rows at all** (0% on all 9 devices), so it changed nothing; the wrongly confirmed attack rows are not 20 times above the threshold under the old model.
- **k = 5 dropped 9% to 40% of the confirmed rows per device**, mostly the new normal behaviour that the repair is meant to learn, and made it worse: false positives 1.4% to 4.2%, detection 0.55 to 0.49.
- So error size under the old model does not separate wrongly confirmed attack rows from the new normal behaviour in this lab. The check is in the code and off by default; do not use it. Not tried: a check using a second signal (endpoint novelty, or the rank / trusted-data tests on the retrained model's behaviour), or dropping rows by their time stretch rather than error. The detection loss from a late, mislabelling operator is therefore still open.

**Dropping confirmed rows by time stretch (`--rebaseline-drop-stretch z`): a small recovery for a large false-positive cost.** The confirmed rows (in time order) are cut into stretches of 200 rows; a stretch is dropped when its median log error under the current model is more than z robust deviations above the median stretch (a new behaviour raises every stretch alike, a wrongly confirmed attack window raises one). Same setting as above (operator at 30 min, 4.5 h, seeds 1-3), mean detection / false positives:

| Setup | Until re-baseline | First 35 min after | After that |
|---|---|---|---|
| Exact operator, no check | 0.75 / 17.4% | 0.76 / 1.3% | 0.72 / 1.4% |
| Misses 30%, no check | 0.75 / 18.8% | 0.60 / 1.3% | 0.55 / 1.4% |
| Misses 30%, z = 3 | 0.77 / 18.5% | 0.61 / 5.2% | 0.62 / 6.4% |
| Misses 30%, z = 6 | 0.74 / 18.1% | 0.61 / 3.5% | 0.59 / 4.5% |
| Exact operator, z = 3 | 0.75 / 19.0% | 0.74 / 6.1% | 0.71 / 7.4% |

- It recovers 4 to 7 points of the lost detection (0.55 to 0.59 / 0.62) but multiplies false positives by 3 to 5 (1.4% to 4.5% / 6.4%), and on an exact operator it only does harm (false positives 1.4% to 7.4%, no detection gain). Dropped shares were 0% on devices 1 to 3 and 9 and up to 31% on 4 to 8, the devices with bursty normal traffic: a normal burst looks like an attack stretch to this check, so it removes what the re-baseline needs to learn.
- Second check that fails, for the same reason as the row version: in this lab, wrongly confirmed attack windows are not separable from legitimate new or bursty normal behaviour by their error under the old model, whether row by row or by stretch. Off by default; not recommended. The detection loss from a late, mislabelling operator remains open.

**Endpoint novelty on the confirmed rows (`--rebaseline-novel-persist s`): the first check that helps, but not for the reason I designed it.** Each device records the remote endpoints (address, port) it used in its first 30 minutes, and for every confirmed training row its time and endpoint (`EdgeAgent.track_endpoints`). Before the re-baseline trains, rows are dropped when their endpoint is outside that early set and appears in fewer than s of the window's 60 s buckets: a new normal service keeps talking to its server (every bucket), an attack window or a scan shows up in a few buckets or once. Same setting as above (operator at 30 min, 4.5 h, seeds 1-3), mean detection / false positives:

| Setup | Until re-baseline | First 35 min after | After that (per seed) |
|---|---|---|---|
| Exact operator, no check | 0.75 / 17.4% | 0.76 / 1.3% | 0.72 / 1.4% (0.77, 0.68, 0.70) |
| Misses 30%, no check | 0.75 / 18.8% | 0.60 / 1.3% | 0.55 / 1.4% (0.55, 0.51, 0.59) |
| Misses 30%, s = 0.5 | 0.72 / 18.0% | 0.77 / 12.2% | 0.69 / 13.7% |
| **Misses 30%, s = 0.2** | 0.76 / 18.3% | 0.84 / 1.8% | **0.78 / 1.5%** (0.86, 0.70, 0.79) |
| Exact operator, s = 0.5 | 0.75 / 18.2% | 0.77 / 12.2% | 0.72 / 13.1% |
| **Exact operator, s = 0.2** | 0.76 / 14.8% | 0.88 / 1.4% | **0.82 / 1.6%** (0.89, 0.78, 0.78) |

- **s = 0.2 closes most of the mislabelling loss**: with a wrong operator (30% of attacks confirmed as normal) detection is 0.78 against 0.55 without the check, at the same false positives (1.5%), and higher than the exact operator without the check (0.72). Each of the three seeds is above its no-check counterpart (+0.31, +0.19, +0.20).
- **But the exact operator gains too (0.72 to 0.82)**, so part of the improvement has nothing to do with mislabelled rows. The gap exact to wrong operator shrinks from 17 points to 4 (0.82 against 0.78). The check removes a large share of the rows on devices 1, 2, 3 and 9 (36% to 84% at s = 0.5, 36% to 65% at s = 0.2) whose normal traffic reaches many endpoints it did not use in its first 30 minutes, and the models then fitted on the persistent core detect more at the same false-positive rate. I did not separate this effect from the removal of wrongly confirmed attack rows.
- **s = 0.5 is too strict**: false positives 12% to 14%, because it also removes endpoints a device legitimately uses less steadily.
- Risk this lab cannot show: a real device whose normal traffic keeps reaching new endpoints (browsing, CDNs) would have those rows removed from the retraining, so the re-baseline would not learn them and its false positives could rise; the first-30-minute profile is also a crude definition of "known". One setting (s = 0.2) was chosen after seeing s = 0.5, 3 seeds, one run each, simulated lab, operator delay 30 min only. Off by default; the unit test suite passes (261) but there is no unit test for the check.

**Endpoint-novelty check with the operator at 60 minutes.** Same check (s = 0.2, set before this run, not retuned), operator confirms at 60 minutes, re-baseline 15 minutes later, 4.5 h, seeds 1-3, no-check numbers from the earlier 60-minute runs. Mean detection / false positives:

| Setup | Until re-baseline | First 35 min after | After that (per seed) |
|---|---|---|---|
| Exact operator, no check | 0.77 / 17.9% | 0.70 / 1.7% | 0.72 / 1.8% (0.76, 0.68, 0.72) |
| Misses 30%, no check | 0.76 / 18.9% | 0.62 / 1.7% | 0.63 / 1.9% (0.62, 0.66, 0.61) |
| **Misses 30%, s = 0.2** | 0.77 / 17.0% | 0.76 / 1.8% | **0.78 / 1.8%** (0.87, 0.76, 0.72) |
| Exact operator, s = 0.2 | 0.76 / 16.4% | 0.79 / 1.8% | 0.80 / 2.1% (0.88, 0.78, 0.75) |

The result repeats at the later operator: with a wrong operator detection goes from 0.63 to 0.78 at the same false positives (1.8%), all three seeds up (+0.25, +0.10, +0.11); the exact operator gains too (0.72 to 0.80), and the gap between exact and wrong operator is 2 points (0.80 against 0.78). The check dropped fewer rows than at 30 minutes (0% to 42% per device against 0% to 65%). The same caveats apply: part of the gain is not from removing mislabelled rows, one setting, 3 seeds, simulated lab with no device whose normal traffic keeps reaching new endpoints.

**Endpoint-novelty check with a device that has natural endpoint churn (`--churn 20 --churn-devices 6 8`).** New in the lab: devices 6 and 8 make 20 short normal exchanges (about 8 packets each) per 5 minutes with servers drawn from a pool of 300 addresses, from the start of the stream, so a third of the pool is known after the first 30 minutes and the rest keeps looking novel. Operator at 30 minutes, s = 0.2, seeds 1 and 2 (two, not three), 4.5 h. Mean detection / false positives over: before the drift, drift until re-baseline, first 35 min after, rest:

| Setup | Before drift | Until re-baseline | First 35 min after | After that |
|---|---|---|---|---|
| Frozen | 0.77 / 2.0% | 0.74 / 17.9% | 0.72 / 18.4% | 0.69 / 21.9% |
| Exact operator, no check | 0.77 / 2.0% | 0.68 / 16.8% | 0.77 / 1.2% | 0.69 / 1.5% |
| Exact operator, check | 0.78 / 2.1% | 0.76 / 16.8% | 0.87 / 1.4% | 0.82 / 1.7% |
| Misses 30%, no check | 0.77 / 2.1% | 0.76 / 17.1% | 0.55 / 1.2% | 0.50 / 1.3% |
| Misses 30%, check | 0.77 / 2.1% | 0.76 / 16.7% | 0.88 / 1.3% | 0.77 / 1.6% |

The check does not hurt the churn devices: after the re-baseline, seed 1's false positives on device 6 are 0.1% and on device 8 1.7% with the check, the same as without it. The check dropped only 1% (devices 6, 8) to 13% (device 6, with a mislabelling operator) of their confirmed rows, against 36% to 65% on devices 1, 2, 3 and 9. **This is a weak test of the risk:** the churn is a small part of these busy devices' traffic (about 160 rows per 5 minutes against thousands), so little was there to be wrongly removed, and the check was effectively not exercised on them. A device whose traffic is mostly churn (a low-rate browser-like device) or churn of the new normal itself was not tested. Seed 2 shows the same pattern.

**Churn on low-rate devices (2 and 3).** First attempt (`--churn 20`) made churn only about 19% of those devices' rows (they are less low-rate than assumed: about 27,000 rows in the 85 minutes before the re-baseline), so it was repeated with `--churn 120`, which makes churn roughly half of their rows before the re-baseline (about 59,000 rows against 27,000 without churn). Same setting (operator at 30 min, s = 0.2, 4.5 h), seeds 1 and 2. Mean detection / false positives:

| Setup (churn 120) | Before drift | Until re-baseline | First 35 min after | After that |
|---|---|---|---|---|
| Frozen | 0.73 / 3.7% | 0.73 / 19.4% | 0.72 / 20.8% | 0.67 / 25.0% |
| Exact operator, no check | 0.73 / 3.7% | 0.72 / 18.8% | 0.80 / 1.5% | 0.79 / 1.8% |
| Exact operator, check | 0.72 / 3.7% | 0.72 / 20.2% | 0.86 / 1.6% | 0.86 / 2.0% |
| Misses 30%, no check | 0.72 / 3.7% | 0.74 / 19.8% | 0.56 / 1.4% | 0.56 / 1.6% |
| Misses 30%, check | 0.75 / 3.6% | 0.71 / 20.3% | 0.86 / 1.5% | 0.82 / 2.1% |

- The shared model alerts on 93% of the churn devices' normal rows (churn is unfamiliar traffic to it); after the re-baseline that falls to 0.0-0.1% on both devices, **with the check as without it**, although the check dropped 31% to 55% of their confirmed rows. The gain in detection repeats (wrong operator 0.56 to 0.82).
- Likely reason (not tested): the churn exchanges all have the same shape (300 bytes up, 900 down, port 443), and the model learns traffic statistics, not addresses, so what is left after dropping the rarely seen endpoints is enough to learn the pattern. Churn with varied sizes, rates or ports, or churn where whole kinds of normal behaviour live only at rarely seen endpoints, could still be hurt by the check; this lab does not have that. The earlier warning for real devices therefore stands, but narrower.
- 2 seeds, one run each; the `--churn 20` runs gave the same pattern.

## Caveats

- One run per setting, one seed. The ordering of local against federated re-baselining in drift A and C is consistent across both periods but is not a measured interval.
- The "operator" is the lab's ground truth, so the confirmed rows are perfectly clean. A real operator's confirmation would be less exact and slower.
- The drifts are my constructions. Drift A and C change only the traffic to a new server; real firmware updates change more.
- Simulated lab only; the live-round failures may depend on this lab's device types and sizes.

## What to do with it

- Offer the operator a "this is normal now" action that triggers a local re-baseline on the confirmed rows, and keep the previous model so it can be rolled back.
- Do not rely on automatic live rounds to follow drift.
- Treat federation as a cold start and threshold tool (`docs/FEDERATION_BENEFIT.md`), not as a drift repair.

## Correction: the training buffer held missed attacks (why the endpoint check helped an exact operator)

**This supersedes the explanations given above for the endpoint check, and affects every earlier re-baseline number on this page.** The re-baseline trains on the agent's training buffer, which keeps the latest 30,000 rows. Rows from before the operator started confirming are admitted by the detector alone, so they include the attacks it missed. On busy devices (4 to 8) the buffer had been refilled with confirmed rows. On devices 1, 2, 3 and 9 it had not: on seed 1, device 3, 8,273 of 15,362 buffered rows were attack rows. So the "exact operator" was not exact: the re-baseline learned missed attacks as normal. The endpoint check removed many of them (seeds 2 and 3: every row it dropped was an attack row; seed 1: 11,277 of 12,614), which is why it also helped the exact operator. The earlier reading, that it removed normal traffic to many endpoints and gave a tighter model, was wrong.

Fix: `--rebaseline-confirmed-only` trains only on rows from after the confirmation started (now part of `--profile drift-repair`). The held-back validation rows, which set the threshold in the non-cross-fit and federated paths, are filtered by the same rule. Operator at 30 or 60 minutes, 4.5 h, seeds 1 to 3, mean detection / false positives after the first 35 minutes:

| Operator | Old buffer | Old buffer + check | Confirmed rows only | Confirmed only + check |
|---|---|---|---|---|
| 30 min, exact | 0.72 / 1.4% | 0.82 / 1.6% | **0.91 / 1.8%** | 0.91 / 1.8% (drops no rows) |
| 30 min, misses 30% | 0.55 / 1.4% | 0.78 / 1.5% | 0.70 / 1.7% | **0.88 / 1.8%** |
| 60 min, misses 30% | 0.63 / 1.9% | 0.78 / 1.8% | 0.79 / 2.1% | 0.89 / 2.2% |

- With an exact operator, keeping only confirmed rows is the whole fix: the check does not change the result.
- With a mislabelling operator both are needed: the check removes mislabelled attack rows and brings detection close to the exact operator (0.88 against 0.91). It does not always remove all of them, and it can remove some normal rows too (next section). The check is worth keeping for the mislabelling case only.
- Cost of the fix: a device needs at least 100 confirmed rows in the window, or it keeps its old model. All devices had that here.

## Re-run with the corrected buffer

46 runs with `--rebaseline-confirmed-only`, all finished; every one re-baselined all 9 devices, and every device trained on confirmed rows only (training-row counts checked against the buffer's composition). Frozen figures are from the earlier runs (no re-baseline, so unaffected). These numbers replace the matching ones above.

**New-service drift, five seeds** (10-minute operator, exact, hours 2-3, detection / false positives; "with check" is the profile's default):

| Seed | Frozen | Old buffer | Confirmed only | Confirmed only + check |
|---|---|---|---|---|
| 7 | 0.71 / 19% | 0.66 / 1.3% | 0.89 / 1.7% | 0.89 / 1.7% |
| 1 | 0.77 / 21% | 0.76 / 1.2% | 0.94 / 1.7% | 0.92 / 1.9% |
| 2 | 0.69 / 19.9% | 0.78 / 1.1% | 0.92 / 1.2% | 0.92 / 1.1% |
| 3 | 0.72 / 21.1% | 0.66 / 0.8% | 0.88 / 1.1% | 0.88 / 1.1% |
| 4 | 0.76 / 21.4% | 0.64 / 1.2% | 0.92 / 1.2% | 0.92 / 1.3% |
| mean | 0.73 / 20.5% | 0.70 / 1.1% | **0.91 / 1.4%** | 0.91 / 1.4% |

The repair is better than reported before: all five seeds beat the frozen model's detection (by 16 to 23 points) at about 1.4% false positives. The earlier "no detection gain" came from the flaw.

**Mislabelling operator at 10 minutes** (seeds 1-3, 85-120 min and 2-3 h):

| Operator | 85-120 min | 2-3 h |
|---|---|---|
| Frozen | 0.76 / 19.3% | 0.72 / 20.8% |
| Exact, no check | 0.93 / 1.1% | 0.91 / 1.3% |
| Misses 30%, no check | 0.78 / 1.1% | 0.78 / 1.5% |
| Misses 30%, check | 0.93 / 0.9% | 0.91 / 1.9% |

(10% missed was not re-run.)

**Operator at 60 minutes** (seeds 1-3, first 35 min after the re-baseline and the rest): exact 0.92 / 2.5% and 0.91 / 2.2%; misses 30% with the check 0.89 / 2.4% and 0.89 / 2.2%.

**Timing drift, five seeds** (hours 2-3): **still not repaired.**

| Seed | Frozen | Cross-fit, adaptive | Random validation rows |
|---|---|---|---|
| 7 | 0.47 / 8.9% | 0.45 / 3.0% | 0.61 / 29.9% |
| 1 | 0.37 / 11.0% | 0.51 / 10.4% | 0.69 / 24.0% |
| 2 | 0.53 / 9.9% | 0.60 / 9.7% | 0.54 / 16.2% |
| 3 | 0.61 / 9.5% | 0.50 / 16.1% | 0.64 / 28.9% |
| 4 | 0.34 / 10.6% | 0.47 / 6.9% | 0.40 / 6.9% |
| mean | 0.46 / 10.0% | 0.51 / 9.2% | 0.58 / 21.2% |

The cross-fit rule is 5 points up in detection on average, but up on three seeds and down on two, with one seed's false positives much worse: not a result to rely on. Random validation rows give more detection at about twice the frozen model's false positives. The verdict therefore did not come from the contaminated buffer.

**Local against federated re-baseline** (seeds 7, 1, 2, plain thresholds): first 35 min local 0.88 / 3.7%, federated 0.85 / 3.9%; hours 2-3 local 0.91 / 1.4%, federated 0.84 / 2.3%. Local is still at least as good, but the gap is 7 points, not the 21 measured before, and the federated version also beats the frozen model (0.72 on these seeds).

**Churn on low-rate devices** (`--churn 120`, devices 2 and 3, operator at 30 min, seeds 1 and 2):

| Setup | First 35 min after | After that |
|---|---|---|
| Frozen | 0.72 / 20.8% | 0.67 / 25.0% |
| Exact, no check | 0.87 / 1.6% | 0.90 / 2.3% |
| Exact, check | 0.87 / 1.5% | 0.90 / 2.2% |
| Misses 30%, no check | 0.69 / 1.4% | 0.65 / 2.1% |
| Misses 30%, check | 0.86 / 1.4% | 0.86 / 2.0% |

The churn tests now do exercise the check: with an exact operator it dropped about a quarter of the confirmed rows on devices 2 and 3 (2,700 to 3,100 of about 11,000), none of them attacks. False positives on those devices after the re-baseline stayed at 0.0% to 0.1%, with the check as without it (78% to 79% of their normal rows alerted before). The churn here still has one shape (same sizes, port 443); varied churn is untested.

**What the check drops** (true labels, all runs with it): at 60 minutes and with the 10-minute mislabelling operator almost only attack rows, except one seed (seed 2) where it also dropped 4,633 normal rows, with an exact operator too, without changing the result. Under churn it also drops normal rows. It can miss many mislabelled rows: at 60 minutes on seed 3 it removed 20,439 of 46,932.

**Still measured with the old buffer, not re-run:** drift C and the first results table, the timing-drift single-seed settings (last-fifth block, quantile and margin sweep), the two failed checks (`--rebaseline-drop-k`, `--rebaseline-drop-stretch`), the 10% mislabelling operator, the `--churn 20` runs, and churn on devices 6 and 8. Conclusions that rest only on those are unconfirmed.

## Varied churn: the endpoint check raises false positives

**This corrects the churn conclusions above, which hold only for churn where every exchange looks the same.** `--churn-style varied` draws each exchange's duration (1-6 s), packet spacing (0.1-1.5 s), both packet sizes (70-1400 bytes) and port afresh; the port is not tied to the server, so (address, port) endpoints almost never repeat. That is deliberately the hardest case for the check. Devices 2 and 3, 120 exchanges per 5 minutes, operator at 30 min, 4.5 h, seeds 1 to 3, confirmed rows only. The simulated packets carry no protocol field, so TCP/UDP was not varied.

All devices, mean detection / false positives:

| Setup | First 35 min after | After that |
|---|---|---|
| Frozen | 0.75 / 23.3% | 0.68 / 26.2% |
| Exact operator, no check | 0.89 / 1.5% | 0.89 / 1.7% |
| Exact operator, check | 0.89 / 4.0% | 0.89 / 4.5% |
| Misses 30%, no check | 0.72 / 1.2% | 0.67 / 1.6% |
| Misses 30%, check | 0.90 / 3.9% | 0.88 / 4.7% |

Churn devices only, share of normal rows alerted after the re-baseline (devices 2, 3):

| Seed | Exact, no check | Exact, check | Misses 30%, no check | Misses 30%, check |
|---|---|---|---|---|
| 1 | 0.1%, 0.1% | 0.4%, 31% | 0.1%, 0.2% | 16%, 26% |
| 2 | 0.2%, 0.3% | 32%, 39% | 0.2%, 0.1% | 32%, 39% |
| 3 | 0.1%, 0.3% | 30%, 17% | 0.0%, 0.3% | 30%, 14% |

- **The check hurts such a device badly.** It drops 44% to 47% of the confirmed rows on devices 2 and 3 with an exact operator, none of them attacks, and 17% to 39% of their normal rows then alert in five of the six device-seed pairs (0.4% in the sixth). Without the check the same devices are at 0.0% to 0.3%.
- **The re-baseline itself copes with varied churn:** without the check, 88% of these devices' normal rows alerted before it and under 1% after.
- **The trade-off is now real.** With a mislabelling operator the check keeps detection at 0.88 instead of 0.67, and costs 4.7% false positives overall instead of 1.6%. With an exact operator it only costs.
- Not tested: a check that tolerates steady churn (for example, dropping rare-endpoint rows only in time stretches where there are unusually many of them), churn that starts only after the drift, and any real device.

## Burst-only endpoint check (`--rebaseline-novel-burst 2`)

The plain check judges each endpoint on its own, so churn on ever-changing ports is all dropped. The variant drops those same rows only in 60 s stretches that hold more than twice as many of them as the median stretch: steady churn is kept, an attack burst is not. With no churn the median is zero and it behaves like the plain check. The factor 2 was set before any run and not retuned. Seeds 1 to 3 of the varied-churn setting are the ones that showed the problem; seeds 4 and 5 are new.

Varied churn, seeds 1 to 5, mean detection / false positives over all devices, and the churn devices' (2, 3) share of normal rows alerted after the re-baseline:

| Operator | Check | First 35 min after | After that | Devices 2, 3 (mean, worst) |
|---|---|---|---|---|
| Exact | none | 0.86 / 1.2% | 0.88 / 1.5% | 0.2%, 0.3% |
| Exact | plain | 0.87 / 3.8% | 0.89 / 4.2% | 25%, 39% |
| Exact | **burst** | 0.86 / 1.2% | 0.89 / 1.5% | **0.2%, 0.3%** |
| Misses 30% | none | 0.74 / 1.2% | 0.72 / 1.5% | 0.2%, 0.3% |
| Misses 30% | plain | 0.86 / 3.8% | 0.88 / 4.2% | 25%, 39% |
| Misses 30% | **burst** | 0.83 / 1.3% | **0.86 / 1.3%** | **0.2%, 0.3%** |

Where the plain check already helped (mislabelling operator, detection / false positives in the last period):

| Setting | No check | Plain | Burst |
|---|---|---|---|
| Operator at 10 min, seeds 1-3 | 0.78 / 1.5% | 0.91 / 1.9% | 0.91 / 1.3% |
| Operator at 60 min, seeds 1-3 | 0.79 / 2.1% | 0.89 / 2.2% | 0.89 / 2.2% |
| Uniform churn, 30 min, seeds 1, 2 | 0.65 / 2.1% | 0.86 / 2.0% | 0.86 / 2.1% |

- **The false-alarm problem is gone** in these runs: with an exact operator the burst check gives the same result as no check (it dropped 950 rows in one run of five and none in the others).
- **Protection against mislabelling is almost all kept.** Under varied churn it is 2 points of detection below the plain check on average (lower on all five seeds, by 1 to 3 points), and 14 above no check. 93% to 99% of what it drops there is attack rows.
- It can still drop normal rows: in the 10-minute seed 2 run it dropped the same 4,633 as the plain check, without changing the result.
- **What it gives up, by construction:** traffic that reaches new endpoints at a steady rate through the whole window is now kept, whether it is browsing or an attacker spreading a quiet attack evenly. A burst less than twice the churn level is also kept. Both this and churn in sessions are measured in the next section.
- Simulated lab only; one factor value tried; no churn that starts only after the drift.
- Off as a plain flag. `--profile drift-repair` set it to 2 after these runs, until the shape check below replaced it.

## Limit cases: churn in sessions, and an attacker spread evenly

Both ran on devices 2 and 3, exact operator at 30 min, 4.5 h, seeds 1 to 3, with no check, the plain check and the burst check (27 runs, all finished). Only an exact operator was used.

- **Churn in sessions** (`--churn-session 60` or `150`): the varied churn above, but each 5-minute stretch's 120 exchanges all start within one window of 60 s or 150 s.
- **Evenly spread attacker** (`--steady 30`, no churn): from the drift on, 30 short upload exchanges a minute per device (2 s each, 1200 bytes up, 100 down), each to a new address and port. The operator never notices it. Its rows are counted separately and are not in the detection or false positive figures.

Last period (after the first 35 minutes), mean detection / false positives over all devices; in brackets, the share of normal rows alerted on devices 2 and 3 after the re-baseline (mean, worst). "Spread out" is the earlier varied churn, same seeds:

| Churn on devices 2, 3 | No check | Plain check | Burst check |
|---|---|---|---|
| Spread out | 0.89 / 1.7% (0.2%, 0.3%) | 0.89 / 4.5% (25%, 39%) | 0.90 / 1.7% (0.2%, 0.3%) |
| Sessions of 150 s | 0.88 / 1.8% (0.1%, 0.2%) | 0.88 / 4.9% (28%, 45%) | 0.88 / 1.9% (0.8%, 2.8%) |
| Sessions of 60 s | 0.87 / 1.7% (0.0%, 0.0%) | 0.91 / 6.9% (47%, 51%) | **0.91 / 7.0% (47%, 51%)** |

- **150 s sessions: the burst check mostly holds**, although it drops rows (4,900 to 9,600 a run, none of them attacks).
- **60 s sessions: it fails completely.** It dropped exactly the rows the plain check dropped, and about half of those devices' normal rows alert. The likely reason is the rule itself: when most 60 s stretches hold no churn, the median is zero and the burst check is the plain check.

The evenly spread attacker: the share of its rows under an alert fell from 96-100% before the re-baseline to 5-8% after it, with every setting. **Those alert figures do not measure detection of this attacker, and the first reading of them (the re-baseline loses it whatever the check) was wrong.** See the next part.

### Why the attacker's alert figures mislead

- **It is too slow to raise an alert by itself, with the original model too.** An alert needs at least 20 rows from the device within 2 s, more than half of them flagged. The attacker gives about 15. With no drift, the original model flags about 80% of its rows but only 0.2% to 1.7% of them are under an alert. With the minimum lowered to 10 rows, 99% are (`python -m experiments_ae.steady_vote_probe`; on the same traffic without the attacker there were no false alerts, but lowering the minimum was not tested in full lab runs).
- **The 96-100% before the re-baseline was the drift, not the attacker.** 96% to 98% of the normal rows on those devices were under an alert then too. The 5-8% afterwards is probably the lab's random attacks raising alerts while the attacker was sending.

So the question has to be asked per row. `python -m experiments_ae.steady_probe <seed> none|plain|absent` repeats the run up to the re-baseline on devices 2 and 3 and scores the same fresh traffic (one hour, with the new service, no random attacks) with the old and the new model. Share of the attacker's rows flagged, 2 devices x 3 seeds:

| Model | Attacker rows flagged |
|---|---|
| Original model | 85% |
| Re-baselined, no attacker before it | 41-74% |
| Re-baselined, plain check removed its rows | 39-90% |
| Re-baselined, trained on its rows (no check; the burst check keeps them too) | **2-4%** |

- **The burst check lets this attacker be learned as normal.** It kept all of its rows, and afterwards almost none of them are flagged. The plain check prevents that. This is the cost expected when the burst check was designed.
- **A re-baseline loses part of the detection even without the attacker** (85% to between 41% and 90%). The new threshold is stricter than the old one (0.40-0.54 against 1.00), so the loss comes from the retrained weights: the new model reconstructs this traffic much better (median error about 1 times the threshold instead of 5.8).
- None of this changes an alert today, because the attacker stays under the 20-row minimum with every model. It would matter for a faster attacker spread the same way, or with a lower minimum or a longer vote. An optional longer vote now catches this attacker without drift, but not once a re-baseline has learned it: `docs/SLOW_ATTACKER.md`.
- The probe used the no-check setting for "trained on its rows"; the burst check dropped no rows in these attacker runs. Not shown: other drift kinds.

**What this meant for the default at the time** (the profile has since moved to the shape check, below). The burst check trades protection against an evenly spread attacker (row level) for fewer false alarms under steady churn. It is also not a general answer to churn: a device whose new connections come in short sessions gets the plain check's false alarms. For such a device, `--rebaseline-novel-persist 0` (no check) avoids them, at the price of the protection against a mislabelling operator.

### The shape check, for churn in sessions

`--rebaseline-novel-shape N` (off as a plain flag, 250 in `--profile drift-repair`; used instead of the burst factor). Of the rows the plain check would drop, it drops only those in a 60 s stretch that holds more than N such endpoints (a spray), or on an endpoint that carries more than N of them in one stretch (a flood). N = 250 was picked from four threshold pairs on recordings from seeds 1 to 3, then fixed.

**Recorded rows, seeds 4 to 6** (not used to pick N; 30% operator mistakes). The run was stopped at the re-baseline and each rule applied to the confirmed rows. Share of normal rows removed (bad) / share of mistakenly confirmed attack rows removed (good), devices 2 and 3:

| Churn | Plain | Burst factor 2 | Shape 250 |
|---|---|---|---|
| 60 s sessions | 44% / 93% | 44% / 93% | **0.0% / 83%** |
| 150 s sessions | 44% / 93% | 16% / 93% | **0.0% / 83%** |
| Spread out | 46% / 92% | 2.0% / 81% | **0.2% / 80%** |
| 60 s sessions, twice the rate | 61% / 92% | 60% / 92% | **0.0% / 92%** |
| 30 s sessions | 45% / 93% | 45% / 93% | **0.0% / 85%** |

A fourth rule (compare with the median of only the stretches that had such rows) was tried and rejected: it still removed 6% to 11% of normal rows in two cases and little of the attack rows in others.

**Full runs, 60 s sessions, seeds 7 to 9** (18 runs, 4.5 h, all finished). Mean of 3 seeds; detection / false positives are over all devices, for the first 35 minutes after the re-baseline and for the rest of the run. The last column is the share of normal rows alerted on devices 2 and 3 after the re-baseline (mean, worst):

| Operator | Check | First 35 min | Rest | Devices 2, 3 normal alerted |
|---|---|---|---|---|
| Exact | None | 0.82 / 2.7% | 0.82 / 3.3% | 0.0%, 0.0% |
| Exact | Burst 2 | 0.88 / 6.3% | 0.85 / 6.9% | 44%, 54% |
| Exact | Shape 250 | 0.82 / 2.8% | 0.82 / 3.3% | **0.0%, 0.0%** |
| 30% mistakes | None | 0.67 / 2.6% | 0.66 / 2.7% | 0.0%, 0.0% |
| 30% mistakes | Burst 2 | 0.87 / 6.2% | 0.84 / 6.2% | 39%, 54% |
| 30% mistakes | Shape 250 | 0.81 / 2.6% | 0.80 / 2.9% | **0.0%, 0.0%** |

- The 60 s false alarms are gone in these runs: with an exact operator the shape check matches no check.
- Against a mistaken operator it keeps most of the protection: detection 0.81 against 0.67 with no check.
- The burst check detects more (0.87 against 0.81), but with more than twice the false positives, nearly all from the two churn devices.

**Limits.**
- 250 is an absolute number tuned to this simulated lab. The busiest normal minute in the recordings from seeds 4 to 6 reached 221 such endpoints, so the margin is small. A real device would need its own value.
- Anything under both limits is kept and learned, including a slow or evenly spread attacker (the burst check keeps the evenly spread one too).
- The full runs cover only 60 s sessions; the other churn cases were checked on recorded rows, not on alerts. The evenly spread attacker was not rerun with this check.

## Timing drift: the buffer was too short

**This replaces "timing drift is not repaired" in the sections above, and the guess that fast traffic may be a limit of the features.**

**Cause.** The re-baseline trains on the training buffer, which keeps the latest 30,000 rows. Under 6x faster traffic that is only 74 to 240 s on devices 4 to 8 (one case 544 s; seeds 11 to 13). Their traffic is bursty, so a model and threshold fitted to so short a slice do not fit the next hour. Quiet devices have the opposite problem: devices 2 and 3 collect only a few thousand rows an hour.

**Offline comparison** (seeds 11 to 13; exact operator; each device re-baselined from each training set, then scored on one fresh hour with random attacks; detection / false positives under alert, mean of 3). No drift, original model: 0.72 / 1.8%.

| Training rows after the drift | Detection / false positives |
|---|---|
| none (original model) | 0.35 / 9.9% |
| latest 30,000 within 15 min (as before) | 0.43 / 12.5% |
| even sample of 30,000 over 15 min | 0.51 / 2.2% |
| even sample of 30,000 over 60 min | 0.62 / 0.8% |
| even sample of 150,000 over 15 min | 0.59 / 3.8% |
| even sample of 150,000 over 30 min | 0.70 / 2.1% |
| **even sample of 150,000 over 60 min** | **0.73 / 1.9%** |

At 15 min devices 2 and 3 detected nothing after re-baselining, and at 30 min device 3 still did not; they need the 60 minutes.

**The option.** `--rebaseline-spread ROWS` trains the re-baseline on an even random sample of the whole confirmed period (`SpreadSample` in `live/rebaseline.py`); the buffer used for everything else is unchanged. The setting is `--rebaseline-spread 150000 --rebaseline-after 3600`. It is off by default and not part of the profile.

**Full lab runs, new seeds 14 to 16** (not used above; drift at 1 h, operator confirms 10 min later, 4 h; results `artifacts/results_lab/TD_*.json`). The last period is 2 h 15 to 4 h, after both kinds of re-baseline have happened:

| Timing drift | Detection / false positives | Per seed |
|---|---|---|
| before the drift | 0.75 / 1.7% | |
| original model | 0.42 / 9.9% | 0.37, 0.39, 0.49 |
| profile as before | 0.53 / 18.2% | 0.77 / 46.4%, 0.37 / 6.0%, 0.46 / 2.1% |
| **profile + spread** | **0.70 / 0.8%** | 0.69 / 1.0%, 0.73 / 0.8%, 0.69 / 0.7% |
| profile + spread, operator misses 30% | 0.53 / 0.5% | 0.53 / 0.5%, 0.63 / 0.7%, 0.45 / 0.4% |

| New-service drift (does the option harm it?) | Detection / false positives |
|---|---|
| profile as before | 0.91 / 1.7% |
| profile + spread | 0.95 / 1.5% |

**What it costs, and what is open.**

- **An hour of waiting.** Until the re-baseline the device behaves like the original model. For the new-service drift, which the old setting repairs after 15 minutes, 3900 to 7800 s was 0.72 / 21.4% with the option against 0.86 / 7.5% without. Use the long setting only where the short one does not work.
- **Nothing tells the operator which kind of drift it is.** There is no automatic choice between the two settings.
- **A mistaken operator still costs detection**: 0.53 against 0.70. The endpoint check removed 67% to 74% of the wrongly confirmed attack rows, so the rest were learned. It also removed normal rows on seeds 15 and 16 (about 11,000 and 146,000 of some 900,000). The check's limits count rows per minute and were set for unsampled rows; they were not retuned for a sample. The old setting was not run with a mistaken operator on this drift.
- **Detection stays low on some devices.** In the offline comparison devices 6 and 7 reached only 0.39 and 0.51.
- **Memory.** 150,000 rows of 115 numbers are about 69 MB per device. Training time on a real gateway was not measured.
- Simulated lab only; one drift strength; 3 seeds, one run each. Not tried with federated rounds, and not on the live web page.

## The drift-repair profile

The profile uses the shape check: it also sets `--rebaseline-novel-shape 250` (limits in "The shape check" above). `--rebaseline-novel-burst 2` gets the earlier burst check back, `--rebaseline-novel-burst 0` the plain check, and `--rebaseline-novel-persist 0` turns the check off. Runs in earlier sections that name the profile with a check used the plain or the burst check, as each section says.

`--profile drift-repair` stands for `--rebaseline local --rebaseline-crossfit --rebaseline-adaptive --rebaseline-novel-persist 0.2 --rebaseline-novel-shape 250 --rebaseline-confirmed-only --min-rows 100` (`--no-rebaseline-confirmed-only` turns that part off). `--operator-confirm-after` must still be given (it is the operator's action); explicit flags win, so `--rebaseline-novel-persist 0` turns the endpoint check off. It is for the new-service kind of drift; for timing drift add the option in "Timing drift: the buffer was too short". It was not tested together with `--profile hardened` or with federated rounds.

```
python -m live.lab_run --endless --speed 20 --hours 4.5 --seed 1 --model artifacts/ae_lab --drift-at 3600 --drift-kind new_service --drift-strength 10 --profile drift-repair --operator-confirm-after 1800 --operator-miss 0.3
```

Checked against the earlier long-flag run with the same settings (`NV2_1`): the endpoint check dropped exactly the same rows on all 9 devices; after the first 35 minutes detection / false positives were identical (0.86 / 1.1%), and in the first 35 minutes they were 0.92 against 0.85 (0.6% both). The logic now lives in `live/rebaseline.py`, tested in `tests/test_rebaseline.py`.

## Reproduce

```
python -m live.lab_run --endless --speed 20 --hours 4 --seed 7 --drift-at 3600 --drift-kind new_service --drift-strength 10 --min-rows 100 --operator-confirm-after 600 --rebaseline local
python -m experiments_ae.drift_report A_frozen A_local A_fed        # reads runtime/drift2_<name>.jsonl
```

`--rebaseline federated`, `--drift-kind timing --drift-strength 2`, and `--drift-strength 40` give the other cells. Logs are in `artifacts/results_lab/drift_logs/`.
