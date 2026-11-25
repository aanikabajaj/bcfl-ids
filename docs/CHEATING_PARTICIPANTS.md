# Random-noise and "evade" cheaters

Open problem from `docs/FIXES_AFTER_SOAK.md` section 3: a participant that sends random noise, or that trains on the traffic it was alerted about so the shared model learns to accept the attack ("evade"), passed the trust checks in a 6-round study (rejected in 10 to 20% and 0 to 80% of rounds). This page says what was added, and what held up when the study was repeated over 3 stream hours. **Short version: the rank-share check for random noise is solid and should be used. The attack-replay check looked perfect in the short study and does not hold up over a long run; do not use it.**

## What was added (all off by default)

| Check | What it looks at | Flag | Verdict |
|---|---|---|---|
| **Rank share** | How much of an update's first-layer energy sits in its 3 strongest directions. An update computed from traffic is built from a few directions; isotropic noise spreads evenly. | `--rank-min 0.3` | **Works.** Noise 0.12 to 0.13 in every round; honest updates 0.50 to 0.94 over 3 stream hours (never below 0.49). No honest update was ever rejected by it. |
| **Attack replay** | The coordinator holds known attack rows (300 per device, from the train window) and rejects an update that lowers the error on them. Absolute form: `--attack-replay-rows 300 --attack-min 0.82`. Relative form: `--attack-gap 0.25` (compares with the ratio on normal anchor rows). | see left | **Not reliable.** See below. |
| Peer cosine | Median cosine of an update to every other update. | `--peer-min` | **Useless.** Honest updates are near-orthogonal to each other (median about 0 to 0.1), so noise cannot be told apart. Kept in the code, do not use. |

An update's effect on the trusted normal rows cannot reveal noise either: honest updates move it by 0.93 to 1.24 and noise by 1.00 to 1.07.

## Short study (6 rounds): looked perfect

5 participants, 600 stream seconds, a round every 100 s (`experiments_ae/poison_live.py`, `artifacts/results_lab/pl2_*.json`). With rank 0.4 and absolute replay 0.82, every random, evade, sign-flip and scaling cheater (1, 2 or 3) was rejected in every round, with no honest update rejected and detection equal to the same-devices control (0.666 / 0.670 / 0.637 against 0.661 / 0.663 / 0.662). Before: random 10 to 20% rejected, evade 20 to 80%, and 38% of honest updates wrongly rejected with two evade cheaters.

## 3-hour study: replay does not hold

Endless lab, a round every 600 stream seconds (17 rounds), 9 devices, device 8 as the cheater (`artifacts/results_lab/meas_*.json`, `fin_*.json`). Honest updates rejected / cheater updates rejected:

| Run | Checks | Honest rejected | Cheater rejected | Detection |
|---|---|---|---|---|
| no cheater | trusted-data check only (replay off) | 20 / 151 | | 0.376 |
| random noise | trusted-data check only | 2 / 134 | 1 / 17 | 0.491 |
| evade | trusted-data check only | 7 / 134 | **17 / 17** | 0.475 |
| no cheater, replay absolute 0.82 + rank | | 67 / 151 (44%) | | 0.477 |
| no cheater, new seed, replay gap 0.25 + rank 0.3 | | 52 / 148 (35%) | | 0.508 |
| random noise, same settings | | 38 / 131 | **17 / 17** | 0.532 |
| evade, same settings | | 41 / 131 | 16 / 17 | 0.495 |

- **The absolute replay limit fails.** Honest updates' error ratio on the attack rows ranged from 0.32 to 1.47 and the evade cheater's from 0.62 to 1.13: they overlap. Honest updates that improve the model lower the error on everything. The clean separation in the short study came from the first rounds.
- **The relative form is better but not reliable.** The gap between the attack-row ratio and the normal-row ratio separated the two (AUC 0.97 on the seed it was tuned on; cutoff -0.25 rejected 5.7% of honest and 88% of evade updates). On a fresh seed the same cutoff wrongly rejected 17% of honest updates (25 of 148), and the false rejections lead to probation, which suppresses more updates (only 3 of 17 rounds published a model).
- **Over a long run the evade cheater is already caught without replay**, by the existing trusted-data check, the size check and reputation (17 of 17 rounds), with honest rejections of 1 to 13%. So replay is both unreliable and unnecessary here.
- A bug found on the way: with replay rows unset, the replay ratio silently used the normal anchor rows, which made one test run reject honest updates for a false reason. Fixed; the 6-round "before" numbers are unchanged by it (they match the earlier published results).

## Recommendation

- **Low-rank noise (tested later, `lowrank` mode in `live/poison.py`)**: the first-layer part is a sum of two random outer products (as concentrated as an honest update), honest size. With the hardened settings and 3 or 4 of 9 compromised it passes every check (rejected 0%; 7-14% with the rank check and no trusted-data check) but does no measurable harm: detection 0.51-0.52 against 0.53 with nobody compromised. A low-rank update aimed at something (such as the `evade` or `flip` updates, rejected 100%) would be caught by the trusted-data check; undirected low-rank noise of honest size is a residual that costs nothing measurable here.
- Use `--rank-min 0.3` with the trusted-data check (`--anchor-rows 300 --anchor-primary`). That rejected the random-noise cheater in 17 of 17 rounds on a fresh seed and in the 6-round study, with no honest rejections attributable to it.
- Leave attack replay off. It needs an attack set the benign-only model does not otherwise have, and did not stay reliable.

## Limits

- An attacker who sends low-rank noise (a few directions) passes the rank check. The trusted-data check still catches large harmful updates of any shape.
- Even without replay, the live federation rejects 1 to 13% of honest updates and published only 4 to 12 of 17 rounds in the no-cheater and cheater runs; the retention guard and the trusted-data check are strict. That cost was there before these checks.
- One run per setting, one cheater in the long runs, simulated lab, no real devices.

Tests: `tests/test_update_checks.py`.
