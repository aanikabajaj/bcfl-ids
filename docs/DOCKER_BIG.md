# Larger container lab: 8 devices, 3 captures, longer windows

Closes the open point "container lab is three devices, one 15-minute run, one seed, thermostat has 55 normal test rows". Internal Docker network, no route out; floods only against the lab's own "cloud" container. Code: `live/docker_big.py` (capture), `experiments_ae/docker_big.py` (analysis). Results: `artifacts/results_lab/docker_big.json`, `docker_big_summary.json`.

## Setup
- 8 device types (thermostat, camera, doorbell, smart plug, sensor, speaker, hub, light bulb), 3 independent captures (seeds 1-3, ~54 minutes each; the seed fixes the attack schedule, the traffic is not seeded).
- Train 60-1500 s, validation 1510-1810 s, test from 1820 s. The test window opens with 10 minutes of normal traffic; then 6 full-rate attacks (15 s), then 6 low-rate attacks (20 s at 5/10/20% of the rate, on ports the device already uses).
- Detector: benign-only autoencoder trained on each device's own normal traffic; also an endpoint-novelty signal and the two combined.
- Units are (capture, device); averages are over units, so the camera's 40,000+ rows do not drown the thermostat's few hundred. Confidence intervals are bootstrap over units.
- False positives are counted only on normal rows at least 450 s after the end of the previous attack.

## Lesson from the first capture (archived, not used)
The first version put an attack every 50-55 s from the start of the test window. The feature extractor keeps statistics over windows up to ~100 s, so normal traffic stayed distorted for 5+ minutes after each attack (camera normal error 4-10x the threshold). False-positive rates of 76-93% on camera/doorbell/speaker were measurement artefacts, and the near-100% detection of the sparse devices was inflated. That data is kept in `docker/capture_big_dense`, `data/dockerbig_dense`, `artifacts/results_lab/docker_big_dense*.json`. **Do not quote its numbers.** The same effect is visible in the new data: normal rows in the 0-120 s after an attack are flagged 27-34% of the time (see the last table). In a deployment, alerts right after an attack end are partly the attack's own tail.

## Results (clean normal rows; 24 units)

How much own normal traffic does a new network need (autoencoder):

| Own normal traffic | AUC | False-positive rate | False alerts/h | Attacks noticed (full / 20% / 10% / 5%) |
|---|---|---|---|---|
| ~1.2 min | 0.988 | 0.3% | 4.3 | 0.99 / 1.00 / 1.00 / 1.00 |
| ~2.4 min | 0.988 | 0.4% | 4.3 | 1.00 / 1.00 / 1.00 / 1.00 |
| ~6 min | 0.985 | 0.3% | 3.6 | 1.00 across |
| ~12 min | 0.984 | 0.6% | 5.5 | 0.99-1.00 |
| ~24 min | 0.982 | 0.7% (0.0-1.6) | 4.7 | 1.00 across |

A minute or two of own traffic is already as good as 24 minutes; more data does not help. This confirms the earlier small-lab finding with 8 devices and 3 captures.

Detector comparison on all own training traffic:

| Signal | False-positive rate | False alerts/h | Attacks noticed (5% rate) |
|---|---|---|---|
| Autoencoder | 0.7% | 4.7 (1.2-8.8) | 1.00 |
| Novelty (new endpoints) | 0.0% | 0.0 | 0.79 (0.69-0.90) |
| Combined | 0.7% | 4.7 | 1.00 |

Per device, autoencoder false alerts per hour: camera 23.5 and speaker 11.0 (the busiest devices), doorbell 4.0, the five sparse devices 0.0 on 300-1300 clean rows.

## Honest caveats
- **Detection is probably too easy here.** Every attack, including 5%-rate ones, was noticed (event = any alert inside the window). These are simulated floods from a scapy cluster against a quiet container network; attack traffic differs strongly from normal. Compare the simulated lab (75% of attacks) and the real CIC-style data. Do not read this as real-world detection.
- Sparse devices have few clean normal rows (thermostat ~125 per capture, baby-monitor-like device ~100-200): their 0.0% false-positive rate has a wide interval (about 0-3%).
- Camera and speaker still produce 11-24 false alerts per hour; the confirmation delay (`docs/CONFIRMATION_DELAY.md`) was not applied here.
- Still containers, not real devices. Real-device testing is on hold.
- Clean-row selection (450 s after an attack) flatters false-positive numbers relative to a network that is attacked often.
