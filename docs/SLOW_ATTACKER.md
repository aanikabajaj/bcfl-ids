# Catching an attacker too slow for the alert vote

An alert needs at least 20 rows (packets) from a device within 2 s, more than half of them flagged. An attacker that opens 30 short upload connections a minute, each to a new server, gives about 15 rows in 2 s. The original model flags most of those rows but never raises an alert for them (`docs/DRIFT_ADAPTATION.md`, "Why the attacker's alert figures mislead").

## The fix: a second, longer vote (`--slow-vote 10 20`)

An alert is also raised when more than half of a device's rows in the last 10 s are flagged and there are at least 20 of them. The existing vote is unchanged. **Off by default.** In the code: `EdgeAgent.set_slow_vote`; in the lab runner: `--slow-vote SECONDS MIN_ROWS`. The live web page and server do not set it.

## Choosing it

`python -m experiments_ae.slow_vote_sweep <seeds>`: original model, no drift, all 9 devices, one hour per run; every rule is applied to the same flags. The rule was chosen on seeds 201-203; the table is seeds 204-206, which agree with them.

| Rule | Attacker rows alerted: 30 / 12 / 6 new servers a minute | Normal rows alerted (worst device) | False alerts per device-hour | Random attack rows alerted |
|---|---|---|---|---|
| As now (2 s, 20 rows) | 6% / 4% / 5% | 1.83% (10.6%) | 10.3 | 72.5% |
| 2 s, 10 rows | 71% / 31% / 31% | 1.84% (10.6%) | 11.9 | 72.5% |
| 2 s, 5 rows | 71% / 48% / 48% | 1.90% (15.1%) | 28.3 | 72.5% |
| **+ 10 s, 20 rows** | **70% / 69% / 23%** | **2.03% (11.6%)** | **11.0** | **74.8%** |
| + 30 s, 20 rows | 65% / 64% / 64% | 3.30% (90.0%) | 14.7 | 74.2% |
| + 60 s, 30 rows | 60% / 58% / 58% | 5.53% (95.3%) | 11.4 | 74.0% |

- The 30 s and 60 s votes catch the slowest attacker but put one device under alert about 90% of the time on normal traffic.
- Lowering the existing minimum to 10 is cheaper in false alarms but much weaker below 30 a minute.
- **With varied churn added on every device** the current rule already alerts on 15% of normal rows; the 10 s vote raises that to 21% (the 10-row minimum: 18%).

**Detection differs a lot between devices** (attacker at 30 a minute, share of its rows alerted, with the 10 s vote):

| Device | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 |
|---|---|---|---|---|---|---|---|---|---|
| Alerted | 91% | 97% | 96% | 40% | 47% | 64% | 82% | **11%** | 98% |

On device 8 the attacker is still mostly missed, because the device's own traffic outnumbers the attacker's (checked later: see "Busy devices" below).

## Full lab runs

Devices 2 and 3 carry the attacker (the two that catch it best, so these figures are the favourable case). Seeds 1-3.

| Setting | | Current rule | With the 10 s vote |
|---|---|---|---|
| No drift, 2 h | attacker rows alerted | 4.4% | **97.5%** |
| | normal rows alerted, other 7 devices | 1.94% | 2.18% |
| Drift and re-baseline, attacker, after the re-baseline | attacker rows alerted | 5.6% | 7.1% |
| Drift and re-baseline, no attacker, last period | detection / false positives | 0.90 / 1.76% | 0.92 / 2.22% |

- Without drift the attacker is caught. Devices 2 and 3 are then under alert about 92% of the time, which is the attack itself: their other rows fall inside the same alert.
- **After a re-baseline that learned the attacker, the second vote does not help.** Those rows are no longer flagged, so no vote can count them. That needs the plain endpoint check (`--rebaseline-novel-burst 0`), which has its own cost (`docs/DRIFT_ADAPTATION.md`).
- During the drift, before the re-baseline, both rules have those devices under alert almost all the time, so the attacker cannot be told apart.
- The drift repair is not harmed: 2 points more detection, 0.5 points more false positives.

## Busy devices: a vote over unfamiliar endpoints (`--new-server-vote`)

**Why they were missed** (seeds 201-203, attacker at 30 a minute). The model flags 82% to 90% of the attacker's rows on every device. But on devices 4, 5, 6 and 8 those rows are only 7% to 13% of the device's traffic, so they never make a majority.

**The rule** (`live/profile.py`, `NewServerVote`; **off by default**, not set by the live web page or server). It counts only rows to endpoints the device did not use while learning: it also alerts when, in the last 10 s, more than half of those rows are flagged and at least a per-device minimum are. In the first 5 minutes the device's endpoints are learned; in the next 5 the minimum is set to 3 times the 80th percentile of such flagged rows per 10 s, never below 10. Rows under the model's own alert are not learned from.

**Choosing it.** The 80th percentile and the factor 3 were picked from several settings on seeds 201-203. A fixed minimum of 10 caught as much but put 96% of normal rows under alert when devices browse. The table is recorded traffic from seeds 204-206, not used for the choice (original model, no drift, 9 devices, one hour):

| Rule | Attacker rows alerted: 30 / 12 / 6 new servers a minute | Worst device at 30 | Normal rows alerted | With varied churn on every device | Random attack rows alerted |
|---|---|---|---|---|---|
| As now | 6% / 4% / 4% | 3% | 1.8% | 15% | 70% |
| 10 s vote | 69% / 69% / 23% | 10% | 2.0% | 20% | 71% |
| **Unfamiliar-endpoint vote** | **97% / 90% / 80%** | **91%** | **1.8%** | **19%** | **75%** |
| Both | 97% / 97% / 83% | 96% | 2.0% | 24% | 75% |

**Full lab runs** (24 runs, all finished). The attacker, 30 a minute, is on devices 5, 6 and 8, the busy ones.

| Setting | | Without | With |
|---|---|---|---|
| No drift, 2 h, seeds 7-9 | attacker rows alerted, per device and seed | 2.5-5.6% | 94-99% in 8 of 9 cases, 2.6% in one |
| | normal rows alerted, the 6 other devices | 6.1% | 6.1% |
| No attacker, churn on devices 2, 3, seeds 7-9 | normal rows alerted on devices 2, 3 | 72% | 76% |
| Drift and re-baseline, no attacker, seeds 7, 8 | normal rows alerted before the re-baseline | 11% | **50%** |
| | normal rows alerted after it | 1.4% | 1.6% |
| Drift and re-baseline, attacker, seeds 7, 8 | attacker rows alerted after the re-baseline | 4-6% | **7-9%** |

- **Until the operator confirms, a new service alerts much more.** Its server is unfamiliar and the model flags it, which is exactly what the rule looks for. Half of all normal rows were under an alert in that stretch.
- **At a re-baseline the confirmed endpoints become known** to the vote (those that passed the endpoint check). Without that step, alerted normal rows after the re-baseline were 2.7% instead of 1.6%.
- **An attacker already learned is still missed.** After a re-baseline that trained on its rows they are no longer flagged, and this vote needs the flag.
- The missed case (device 5, seed 9) is most likely a high minimum learned from traffic in the learning period; this was not checked.
- False alerts did not become more frequent: separate false-alert onsets per device-hour fell in all four settings, because alerts last longer.
- **On devices that keep reaching new servers the vote adds little.** They learn minimums of about 80 to 700 rows, which a slow attacker stays under.
- Whatever the device talks to during its first 10 minutes counts as familiar, so an attacker already active then is not new. It also cannot see an attacker using servers the device already uses.

## Limits

- A floor remains: below about 2 rows a second the 10 s vote cannot fire, and at 6 connections a minute only 23% of rows are alerted. An attacker can always go slower.
- One attacker shape (2 s uploads of 1200 bytes). Simulated lab only; no real devices.
- The rows-flagged step still limits everything: what the model does not flag, no vote can catch.
