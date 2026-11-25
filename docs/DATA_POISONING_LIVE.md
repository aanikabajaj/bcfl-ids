# Data poisoning in the live system: own-device trusted check

Follow-up to `docs/DATA_POISONING_AE.md`, where testing each update on the trusted rows of its own device removed the honest rejections and held at 3 and 4 of 9 poisoners (offline, simulated dataset model). This page is the same idea in the live federated loop. **Result: it does not carry over. The live problem is not fixed.**

## What was added (off by default)
- `Coordinator.set_anchor(rows, max_ratio, by_device=...)` and `--anchor-own` in `live/lab_run.py`: with it, each update is tested on the trusted normal rows of the update's own device (pooled rows for a device without its own).
- A new live poisoning mode `flip` (`live/poison.py`): the agent trains only on the traffic it was alerted about, as if it were normal (the live version of the dataset study's label_flip). `evade` (clean rows plus alerted rows) already existed.
- `experiments_ae/poison_live.py` gained `--anchor-own --anchor-max --min-rows --seconds --round-seconds --groups`. Summary: `experiments_ae/summarise_poison_live9.py`. Test: `tests/test_update_checks.py` (own-device ratios).

## Study: 9 participants, 1800 stream seconds, round every 100 s, 11 rounds, anchors 300 rows per device (`artifacts/results_lab/pl9_*.json`)
Attacker updates rejected / honest updates rejected / detection / false-positive rate. "None" = no trusted-data check (gate and reputation only).

| Attack, compromised | None | Pooled check | Own-device check |
|---|---|---|---|
| no attacker | - / 28% / 0.46 / 1.7% | - / 28% / 0.46 | - / 30% / 0.48 |
| flip, 1 | 18% / 17% / 0.34 | 82% / 21% / 0.35 | 91% / 22% / 0.34 |
| flip, 2 | 9% / 18% / 0.28 | 50% / 18% / 0.29 | 50% / 15% / 0.29 |
| flip, 3 | 18% / 7% / 0.25 | 85% / 35% / 0.26 | 88% / 27% / 0.30 |
| flip, 4 | 51% / 20% / 0.27 | 73% / 35% / 0.26 | 74% / 43% / 0.26 |
| evade, 1 | 91% / 16% / 0.35 | 91% / 16% / 0.34 | 91% / 18% / 0.37 |
| evade, 2 | 50% / 6% / 0.29 | 50% / 10% / 0.28 | 50% / 10% / 0.27 |
| evade, 3 | 88% / 13% / 0.23 | 88% / 18% / 0.22 | 91% / 22% / 0.30 |
| evade, 4 | 63% / 8% / 0.23 | 71% / 20% / 0.24 | 71% / 24% / 0.28 |

False-positive rates are 1.7-2.0% in every cell.

## Reading it
- **The trusted-data check helps against `flip`**: attackers rejected 9-51% without it, 50-91% with it. The own-device version is slightly better than the pooled one (91 against 82% at one attacker, 88 against 85% at three) but not by much. It does nothing for `evade` (the rejections are the same as with no check), whose update trains on normal rows too and so does not raise the error on normal data.
- **Detection is not restored.** With no attacker detection is 0.46; with compromised agents it is 0.22-0.37 in every variant, with or without a check. The own-device check recovers about 0.04 at best (flip/3: 0.25 to 0.30).
- **Honest rejections do not fall; they rise.** Without any check, 28% of honest updates are rejected even with no attacker. The cause is the existing gate: of the rejection reasons in a clean 9-participant run most were "update too large" (norm ratio 2.0-3.8 against a limit of 2.0) and a few "direction disagrees" (cosine below 0.1); the trusted-data check itself rejected one update (own) or none (pooled). Under attack the checks add rejections (35-43% at flip/4).
- Unlike the offline study, the pooled check is not the source of honest rejections here: live updates are small (learning rate 1e-4, one epoch), and honest updates' error ratios sit at 0.8-1.2 on the pooled rows, so there was no offline-style penalty for the own-device version to remove.

**Update: the gate problem described next has been fixed (honest updates were rejected because update size grows with row count); with a row cap, the rank check and the anchor-primary setting no honest update was rejected and all compromised updates were: see `docs/GATE_FIX.md`.**

## What is still open
- The 28% honest-update rejection with nobody attacking comes from the gate's size and direction tests, which are too strict for this lab; that is its own fix (for example `--anchor-primary`, which replaces the direction test, or a looser size limit) and was not tried here.
- Live federation hurts detection by itself (`docs/FIXES_AFTER_SOAK.md`: 0.46 here against a frozen model's higher figure); this study does not use the drift gate, so the detection column mixes the poisoning with that effect. A frozen-model baseline on the same window was not run.
- One lab seed, 11 rounds, one run per cell; differences of a few points are within noise.
