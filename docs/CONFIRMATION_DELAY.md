# What the confirmation delay costs per attack

Open point from `docs/FIXES_AFTER_SOAK.md` section 4: the delay removed false alerts, but attack-row detection fell from 70% to 62% (the noisy baby monitor, device 4, from 72% to 29%), measured per row, not per attack. A delay of D seconds removes the first D seconds of every alert, so rows are lost even when the attack is still noticed. This page counts per attack. Simulated lab, 9 devices, test split, 20 attack windows per device (180 in all), 2 s vote; `experiments_ae/lab_delay_events.py`, `artifacts/results_lab/delay_events.json`.

## Per attack, with the delays the validation rule chooses (budget 6 false alerts per device per hour)

| Device | Delay | Attacks noticed (no delay -> delay) | Median time to first alert | Row detection | False alerts per hour |
|---|---|---|---|---|---|
| 1 (thermostat-like) | 5 s | 15/20 -> 14/20 | 0.4 s -> 5.4 s | 0.81 -> 0.55 | 12.1 -> 0 |
| 4 (baby monitor) | 10 s | **16/20 -> 10/20** | 0.5 s -> 10.3 s | 0.72 -> 0.29 | 126 -> 0 |
| the other 7 | none needed | unchanged | under 1 s | unchanged | 0 |
| **All 9 (180 attacks)** | | **135 -> 128 (75.0% -> 71.1%)** | | 70% -> 62% | |

- **Device 1: the row figure overstated the loss.** Row detection fell by a quarter, but only 1 of 20 attacks was lost; the cost is 5 s of extra warning.
- **Device 4: the loss is real.** A third of its attacks are no longer noticed (6 of 16). Overall the delay costs 7 of 180 attacks (4 points), half of what the row figure suggested, and all of that loss is on one device.
- A fixed delay for every device is much worse: 2 s notices 120/180, 5 s 107/180, 10 s 88/180, 20 s or more 0/180 (the attack windows are 15 to 40 s, and a 20 s delay leaves almost nothing).

## The cost depends on the false-alert budget

Same measurement, delays re-chosen on validation for other budgets (test split):

| Budget (false alerts per device per hour) | Delays chosen | Attacks noticed | Mean test false alerts per device per hour |
|---|---|---|---|
| 3 or 6 | device 1: 5 s, device 4: 10 s | 128/180 (71.1%) | 0.0 |
| 12 | device 1: 2 s, device 4: 10 s | 129/180 (71.7%) | 0.0 |
| 20 or 40 | device 4: 5 s | 133/180 (73.9%) | 3.3 (device 4: 17.2, one every 3.5 minutes) |
| none (no delay) | | 135/180 (75.0%) | 15.4 (device 4: 126) |

On device 4: a 5 s delay notices 14/20 attacks with 17 false alerts an hour; a 10 s delay notices 10/20 with none. There is no setting with both few false alerts and few lost attacks on that device.

## Tried: delay only the weak alerts

`confirm_adaptive` raises an alert at once when the median error of the last 20 rows is at least `strong` times the threshold, and waits the delay otherwise. For each device the (delay, strength) pair was chosen on validation (`experiments_ae/lab_delay_adaptive.py`). **It did not help**: the validation rule kept the plain delay on every device, and the full table for device 4 shows why. Its false alerts are not weak: normal rows flagged by the vote have a median error of 1.98 times the threshold, while its real attacks are at 1.38 times. Strength cannot separate them, and any setting that rescues attacks brings the false alerts back (for example 10 s with strength 1.5: 13/20 noticed, 120 false alerts an hour). The function and tests are kept (`tests/test_confirm_delay.py`); it is not used by the model.

## What this means

- The per-row figure was misleading in size but not in direction: overall about 4 points of attacks lost (not 8), concentrated on the one noisy device.
- The problem is the device, not the delay. Device 4's normal traffic produces bursts that look as strong as its attacks, so no confirmation rule can remove its false alerts for free. The way out is a better model for that device (a threshold or model fitted to its own bursty normal traffic, or features that capture its bursts), not a cleverer delay. **Done afterwards: a model fitted to device 4's own traffic notices 20/20 attacks with 0 false alerts and no delay; see `docs/DEVICE4_OWN_MODEL.md`.**
- The delay is a dial the operator sets with the false-alert budget; the table above gives the exchange rate (budget 6: 128 attacks; budget 20: 133, but device 4 raises a false alert every 3.5 minutes). The shipped model `ae_lab_calm` uses budget 6.

## Limits

- Simulated lab, one seed, 20 attack windows per device; one device (4) carries the whole effect, so the totals have wide uncertainty.
- An attack counts as noticed if any alert fires inside its window; it does not say how early.
- The container capture and its delays were not re-measured per attack.
- These runs shared the machine with a container capture, which does not affect these numbers (they read stored data).
