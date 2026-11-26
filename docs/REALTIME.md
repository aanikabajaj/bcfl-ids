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
