# Device 4 (baby monitor): a model fitted to its own traffic

Open point from `docs/CONFIRMATION_DELAY.md`: with the shared lab model, device 4 raised 126 false alerts per hour. A confirmation delay cut that to 0 but lost 6 of 16 noticed attacks (10/20 left). Simulated lab, test split, 20 attack windows.

## Diagnosis (`experiments_ae/lab_device4_diag.py`, `lab_device4_median.py`)
- With the shared model, device 4's normal rows have a median error of 0.13x the threshold but a 99th percentile of 3.4-3.7x. Its attacks sit at a median of 1.4x. Normal bursts are as loud as the attacks, so no threshold, vote length or minimum-row setting separates them: every setting that met the false-alert budget on validation noticed 0/20 attacks.
- A rolling-median rule (alert when the median error over the last W seconds exceeds c x threshold) helped a little: best within budget was W=20 s, c=1.25, 11/20 noticed with 0 false alerts, against 10/20 for the delay. Not enough.

## Fix: a model for the device itself (`experiments_ae/lab_device4_own.py`)
Own feature scale, own autoencoder (same 115-64-32-64-115 shape, 15 epochs on up to 80,000 of the device's normal training rows), own threshold at the 99.9th percentile of its training errors, the same 2 s vote.
- With its own model, normal rows are at 0.02-0.18x the (99th-percentile) threshold and attacks at a median of about 50x, instead of 1.4x. The bursts were only "loud" because the shared model had never seen them.
- **Test: 20/20 attacks noticed, 0 false alerts per hour** (shared model: 16/20 and 126/h; shared model plus 10 s delay: 10/20 and 0/h). No confirmation delay needed.
- Same result with three training seeds (0, 1, 2). The 99.5th-percentile threshold also noticed 20/20 but gave 11.5 false alerts per hour on test, though it passed the 6-per-hour validation budget (4.5), so the validation window was too short to pick the threshold finely. The 99.9th percentile is the safe choice.

## Wired into the live system
- `python -m live.own_model --device 4` fits the model from the device's normal training rows and saves it to `artifacts/own_models/device_4` (same layout as a shared model; 15 epochs, up to 80,000 rows, threshold at the 99.9th percentile of its own errors).
- `python -m live.lab_run ... --own-model 4=artifacts/own_models/device_4` (repeatable) makes that device's `EdgeAgent` score with its own model (`own_model=True`). It never takes part in federated rounds (`ready()` is false) and never has a shared model installed (`install()` leaves it alone), so it can neither be changed by nor change the shared model. The other eight devices are unchanged. Test: `tests/test_own_model.py`; the full suite passes (257).
- `lab_run` now also reports `false_alert_onsets_by_device` and `benign_rows_by_device` (alert state carried across ticks; the older total restarts at every tick and can count one long alert several times).

### Live test: endless simulated lab, 3 stream hours, seed 7, shared model `ae_lab_calm` (its delays still apply to the other devices)
| | Shared model (device 4: 10 s delay) | Device 4 on its own model |
|---|---|---|
| Attack rows alerted, all 9 devices | 63.0% | **69.8%** |
| Normal-row false-positive rate | 0.000% | 0.014% |
| False alert onsets, device 4 | 0 | **15 in 3 h (5 per hour)** |
| False alert onsets, other 8 devices | 0 | 0 |

The same four runs with federation on (round every 10 minutes, drift gate 5%, retention guard) gave identical numbers: the drift gate never opened, so no round was published.

### Threshold quantile, three lab seeds (3 stream hours each, `ae_lab_calm`, frozen)
The 99.9th percentile gave 15 false alerts in 3 h (5 per hour) at seed 7. A higher quantile and two more seeds (`d4_s<seed>_{shared,q999,q9995}.json`):

| Seed | Shared model (10 s delay): detection / device-4 false alerts | Own model, 99.9th pct | Own model, **99.95th pct** |
|---|---|---|---|
| 1 | 0.677 / 0 | 0.733 / 17 | **0.733 / 7** |
| 2 | 0.696 / 0 | 0.758 / 18 | **0.758 / 6** |
| 7 | 0.630 / 0 | 0.698 / 15 | **0.697 / 4** |

False alerts on the other eight devices were 0 in every run. The 99.95th percentile keeps the same detection (about 6-7 points above the shared model) with 4-7 false alerts in 3 hours (1.3-2.3 per hour, inside the 6-per-hour budget), so it is now the default of `live.own_model` (`--q 0.9995`). It is still not zero, and the live false alerts of the shared model plus delay (0) stay lower; the price of the shared model was 6 of 16 attacks lost on this device (offline) and 6-7 points of detection.

Read this honestly:
- The gain is real in direction (about 7 points of attack rows, all from device 4, since the other devices are identical) but the offline "0 false alerts" did not carry over: in a fresh live stream device 4 raised 5 per hour, inside the 6-per-hour budget but not zero. The offline result used one recorded test split; the live lab draws new traffic.
- Attacks noticed per event were not counted live, only attack rows; the offline per-attack result (20/20) has not been repeated live.
- One lab seed, one 3-hour run.

## Limits
- Simulated lab only, one lab seed, 20 test attacks on one device; the 99.9th-percentile choice was made after seeing both splits, so the 0 false alerts is only partly out of sample.
- Time to first alert was not measured; with the 2 s vote it should be a few seconds, but not confirmed.
- Per-device models mean the device trains on its own traffic (a few hundred thousand rows here), which for a new device means collecting normal traffic first (`docs/DOCKER_BIG.md`: one to two minutes was enough on the container lab). It also removes the federation benefit for that device.
- Not tried on the other 8 devices (they did not need it) or on low-rate attacks.
