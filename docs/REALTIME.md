# Real-time additions: how to run them

All of this is additive. The original demo (`start.bat`, port 8000) is untouched. Install once: `pip install -r requirements.txt -r requirements-live.txt`.

## Pieces

| Piece | Code | What it does |
|---|---|---|
| Autoencoder (dataset) | `bcfl_ae/`, `experiments_ae/` | Benign-only federated autoencoder on N-BaIoT. Results: `docs/RESULTS_AE.md`. |
| Feature extractor | `live/extractor.py` | Packets in, the 115 features out (damped windows, 5 decay rates). Not verifiably identical to the 2018 extractor. |
| Virtual lab | `live/lab.py` | Nine simulated device behaviours plus ten scripted attacks, a ground-truth log, a fast pcap writer. Sends nothing on any network. |
| Edge agent | `live/edge.py` | One gateway: extractor, model, threshold, vote, alerts, local training on its own normal traffic. |
| Federation | `live/federation.py` | Coordinator (trust gate, reputation, trimmed mean, threshold vote), versioned model registry, scheduled rounds with hot swap. |
| Live page | `live/app.py`, `live/lab_engine.py`, `frontend/live.*` | Two modes: dataset replay and lab packets (with live federated rounds). |
| Headless runner | `live/lab_run.py` | Same pipeline without a browser. Used for the soak test. Options: `--attack/--attackers` (compromised agents), `--chain-rpc` (batched chain ledger). |
| Latency harness | `live/latency.py` | Per-packet time from arrival to verdict, in real time. |
| Batched chain ledger | `live/chainqueue.py`, `blockchain/contracts/TrustLayerBatch.sol` | One transaction per round, sent by a background worker; an outbox on disk survives a chain outage or a crash. |
| Flower channel | `live/flower_bus.py` | Rounds over gRPC between the coordinator and the agents; falls back to direct calls if the bus fails. |
| Poisoned agents | `live/poison.py` | sign flip, scaling, random noise, and "evade" (learn the attack as normal). Only against this lab. |
| Container lab | `docker/`, `live/docker_lab.py`, `live/pcaptail.py` | Three device containers + cloud on an internal Docker network, a sniffer, ground truth, and a fast pcap reader that can follow a growing file. |
| Start script | `start_live.bat` / `scripts/start_live.py` | Starts the dashboard and opens it (`--chain` adds a local chain). |

## Commands

Build the lab data and the lab model (about 25 minutes, mostly the overfitting checks):

```
python -m experiments_ae.build_lab
python -m experiments_ae.lab_ae tune
python -m experiments_ae.lab_ae build --frac 0.15 --epochs 1 --q 0.99 --window 80
python -m experiments_ae.lab_vote
python -m experiments_ae.lab_domain
python -m experiments_ae.summarise_lab
```

Run the live page: `python -m live.app`, then open http://127.0.0.1:8001/live. Pick "lab packets", choose a scenario, tick "live federated rounds" to watch models being replaced, press Start.

Besides the three recorded scenarios, lab mode has two that generate traffic until stopped (`live/operator_demo.py`):

- **lab change.** Press "Simulate the change" (every device starts talking to a new cloud service), then "Confirm as normal". After 15 minutes of stream time every device re-trains on its own, with the same code and settings as the `drift-repair` profile, and gets its own threshold. The operator is simulated from the lab's ground truth; "operator misses 30% of attacks" makes it fallible. The stream pauses for a minute or two while re-training. Federated rounds are not run in this scenario. The error chart is rescaled per device so that one threshold line still applies.
- **lab slow.** A slow attacker on devices 2, 3 and 5 from 30 s on. Those devices' normal rows are then left out of the false-alarm figure, with or without the extra rules, because an alert on a device under attack is not a false one.

"Extra rules for quiet attackers" (any lab scenario, set before Start) turns on `--slow-vote 10 20`, `--new-server-vote` and `--server-volume-vote`. They first learn from 16 minutes of traffic that is not shown.

One run of each in the browser (seed 1, not a measurement): in "lab change", false alarms over the last 5 stream minutes were 18% after the change and 0.9% after re-training; in "lab slow", the attacker's rows under an alert were 13% without the extra rules and 92 to 95% with them. The timing-drift repair (`--rebaseline-spread`) is not on the page: it needs an hour of 6x-rate traffic.

**What an alert shows** (`live/explain_alert.py`). Lab alerts name the rule that raised them and what it saw (for the volume rule: how much went to which server, and the limit). The model's worst features are shown only when a rule rests on the model's flags; they are not a tested account of why the model flagged the row.

**Model check before installing** (`Coordinator.verified_load`). A published model is installed only if its weights have the hash recorded for that round on the ledger; otherwise the old model stays live. With the batched chain ledger the chain is read once the round's commit is confirmed (waiting up to 3 s); until then the server's local copy is used, and the round says so. The live page runs no chain, only the in-memory ledger. This catches a model file changed after publication. It does not catch a dishonest server, which writes both the model and the ledger.

**One verdict per client per round.** Both contracts and the in-memory ledger reject a second one. When the batched ledger replays its outbox, a job the chain already holds is marked done without being sent again, and a job that contradicts the chain is set aside as `rejected_*.json` and counted in `rejected_jobs`. The check adds one stored value per verdict, so gas per round is higher than the figures in `docs/RESULTS_LAB.md`, which were measured before it. It does not prove which device produced an update.

Headless run with federated rounds: `python -m live.lab_run --split test --speed 20 --federate --round-seconds 150`.

Federated runs now have the safeguards on by default (rounds run only if normal traffic has changed; updates are checked). Rounds are also off with the safeguards on; with `--operator-confirm-after` the devices retrain locally instead. Add `--allow-rounds` to run guarded rounds, or `--no-safeguards` to reproduce older unguarded results, including the first soak. Guarded rounds still do worse than a frozen model: see `docs/GATE_FIX.md`.

Soak test: `python -m live.lab_run --endless --speed 1 --hours 24 --federate --round-seconds 600 --log runtime/soak_fed.jsonl`. Run it from a copy of the project with its own virtual environment (the first soak runs died when the shared environment was modified or the session ended).

Poisoning study, chain latency, fault injection, Flower check and container lab:

```
python -m experiments_ae.poison_live          # about 10 minutes
python -m experiments_ae.chain_latency        # needs Node (starts two local chains)
python -m experiments_ae.fault_report
python -m live.flower_selfcheck
python -m live.docker_lab run --minutes 15.5  # needs Docker Desktop; then:
python -m live.docker_lab analyse
python -m experiments_ae.summarise_lab        # writes docs/RESULTS_LAB.md
```

Paper and report: see `docs/PAPER_RECONCILIATION.md`.

## Known limits (also in `docs/RESULTS_LAB.md`)

- The lab is simulated by this project, so lab numbers show that the pipeline works, not how it performs on real devices.
- Low-rate attacks (junk, scans, stealth) on busy devices are mostly missed.
- A model trained on N-BaIoT flags about 92% of normal lab traffic; each deployment needs its own model.
- Continued fine-tuning on live traffic lowered the threshold round after round on a stationary lab; a guard rail holds it at half the validated value.
- Safeguards added after the soak (drift gate, attack-retention guard, trusted-data check, per-device confirmation delay) and what each measured: `docs/FIXES_AFTER_SOAK.md`. Run the federated lab with `--drift-min 0.05 --retention-min 0.9 --anchor-rows 300 --anchor-primary`; use `--model artifacts/ae_lab_calm` for fewer false alerts.
- 24-hour soak (finished 2026-11-16): no crash, memory levels off at about 1 GB. Live federated rounds drove the threshold to its floor and detection to about 2%, while the frozen model held about 66%. Use the frozen model on a stationary lab.

- Low-rate attacks: an endpoint-novelty second signal (live/profile.py, --novelty-k 3 --profiles artifacts/profiles_lab.json), measured in docs/LOW_RATE_ATTACKS.md.

- Does federation help? Many sites with little data each: docs/FEDERATION_BENEFIT.md (python -m experiments_ae.fed_benefit).

- Threshold rule for federated rounds: the pooled 99.5th percentile is the recommended setting (--threshold-rule pooled), see docs/THRESHOLD_RULES.md.

- Cheating participants (random noise, evade): rank-share and attack-replay checks on updates, `docs/CHEATING_PARTICIPANTS.md`.

- Threshold poisoning and trimming for the pooled rule: `--threshold-trim-sites`, see the last section of `docs/THRESHOLD_RULES.md`.

- Confirmation delay per attack (not per row): `docs/CONFIRMATION_DELAY.md`.

## Verifying live rounds (`--verify`, off by default)

`python -m live.lab_run --federate --allow-rounds --verify [--ipfs] [--chain-rpc http://127.0.0.1:8545]`

On the live page: tick "sign and re-check rounds" (with "live federated rounds"); the result appears when the run ends or
is stopped. The page keeps its ledger in memory; only the command line writes to a chain. `python -m live.flower_selfcheck
--verify` does the same over Flower.

Each device gets its own key and signs its update, and its error statistics of the candidate model, for one round of the
run. The coordinator refuses what is unsigned. Updates and global models are stored under the hash that goes on the ledger
(the private IPFS node with `--ipfs`, else a local folder). With a chain, the batched contract also refuses an update that
is not signed with the device's key; the chain must then be up when the run starts, and verdicts signed for a contract that
is later replaced are set aside. At the end every round is replayed with the coordinator's own gating code, and the voted
threshold and the retention guard are recomputed from the signed statistics. `audit.json` in the registry folder holds the
signatures, statistics and file hashes.

Limits: all keys are made inside one program. Not re-checked: local re-baselining (it does not pass through the
coordinator) and whether a device was left out of a round. The threshold is not anchored on the ledger, so it is compared
with what the run recorded. Reports are checked by the auditor, not by the contract. With the safeguards on, rounds are off
unless `--allow-rounds`, and then run only when drift is seen. Gas figures measured before the signature check no longer
apply to the batched contract.
