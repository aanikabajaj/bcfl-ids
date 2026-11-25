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

On device 8 the attacker is still mostly missed. The likely reason is that the device's own traffic outnumbers the attacker's, so flagged rows stay below half; this was not checked.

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

## Limits

- A floor remains: below about 2 rows a second the 10 s vote cannot fire, and at 6 connections a minute only 23% of rows are alerted. An attacker can always go slower.
- One attacker shape (2 s uploads of 1200 bytes). Simulated lab only; no real devices.
- The rows-flagged step still limits everything: what the model does not flag, no vote can catch.
