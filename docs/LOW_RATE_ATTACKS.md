# Low-rate attacks: a second signal

Problem: the autoencoder misses attacks that send few packets next to a device's normal traffic (junk, scans, UDP-plain, stealth attacks). On the simulated lab it caught 0%, 2%, 44% and about 2% of their rows.

Why: the autoencoder judges 115 statistics of the device's recent traffic. A trickle of attack packets barely moves them, because normal traffic dominates the totals.

## What was added

An **endpoint-novelty signal** (`live/profile.py`, option `novelty_k` in `live/edge.py`, flag `--novelty-k` in `live/lab_run.py`). Each device learns the set of remote endpoints (address and port) it uses in normal traffic. An alert is raised when at least 3 packets in 5 seconds go to or from an endpoint outside that set. It is independent of the autoencoder, so the two are combined with OR. It is **off by default**; the profile comes from the normal training traffic (`artifacts/profiles_lab.json`, written by `experiments_ae.lab_profile`) or from a learning period at the start of the stream.

## Results

### Simulated lab (the favourable case)

| | Detection (all attack rows) | False positives | False alerts per device-hour |
|---|---|---|---|
| Autoencoder only | 67.2% | 1.65% | 15.2 |
| Autoencoder + novelty (live pipeline, test split) | 99.9% | 1.65% | 15.2 (all from the autoencoder) |
| Stealth attacks (3 to 8% intensity), offline | 2.3% to 99.6% | | |

Junk, scans and UDP-plain went from 0%, 1% and 41% to 100%, 98% and 100%. **Do not read this as a real result.** The lab's attacks target hosts the devices never talk to, so the novelty signal is certain to see them. It shows the integration works and adds no false alerts; it says little about real networks.

### Container lab (the hard case, real packets)

In the container lab the attacks go to the same server the devices use every day, on ports that server offers. Two captures, three devices each, the autoencoder trained on that capture's own normal traffic.

| Capture | Autoencoder | Novelty | Combined | False positives (normal rows) |
|---|---|---|---|---|
| Full-rate attacks, 15 min | 76.2% of attack rows | 90.4% (k = 3) | 90.4% | 1.1% (all from the autoencoder; novelty 0%) |
| Attacks at 5 to 20% of the nominal rate, 16 min | 9 of 10 windows at 5% rate had an alert, but only 43% of their rows | 97% of rows, 10 of 10 windows | 97% | 2.7% autoencoder, 0% novelty |

All 18 low-rate attack windows were noticed by the novelty signal (the autoencoder noticed 14 of 18 at some point, but covered much less of each window). Per attack, share of the window's packets under an alert, novelty against autoencoder: junk 99% against 23%, UDP 99% against 12%, ACK 100% against 73%, SYN 100% against 74%, UDP-plain 74% against 3%. Details per window are in `artifacts/results_lab/docker_lowrate.json`.

## On the live page

Lab packets mode has an "alert on new destinations" box, off by default. It uses the profiles from `experiments_ae.lab_profile`. It is separate from "extra rules for quiet attackers", whose three rules do not include this signal, which is why junk and gafgyt scan stayed at 0% on the page.

Share of attack packets flagged, one run each of the page's engine at 10x:

| Setup | Attack scenario | Stealth scenario | gafgyt junk (attack scenario) | Normal packets flagged (attack scenario) |
|---|---|---|---|---|
| Neither option | 74.2% | 1.8% | 0% | 0.96% |
| Extra rules | 82.8% | 14.5% | 0% | 1.13% |
| New destinations | 99.8% | 97.5% | 99.9% | 0.96% |

The same caution as above applies: the simulated lab's attacks go to hosts the devices never use. When the operator confirms a lasting change, the destinations in the confirmed traffic are added to the profile.

The cost of a lasting change is large with this option. In one run of the lasting-change scenario, normal packets flagged were 2.0% before the new cloud service, 100% after it started, and 0.8% after the operator confirmed it and the devices re-trained.

## What this does not solve

- **Attacks that stay inside endpoints the device already uses.** UDP-plain aims at port 53 of the same server, which the devices already use for DNS. It was caught only 31% to 99% of the time depending on the device and rate, and I have not traced why it varies. An attacker who knows about the profile can always stay inside it, with a flood to a port the device normally uses.
- **Devices whose normal traffic keeps reaching new endpoints** (browsing, CDNs, firmware servers that rotate). The container devices used only 2 or 3 endpoints each and the test windows were a few minutes long, so the 0% false-positive result is weak evidence. A live learning period of 5 minutes was not enough on the simulated lab: rare endpoints (firmware server every 30 minutes) appeared after the period and raised false alerts, taking false positives to 6.9%. The profile has to come from long normal training traffic.
- **A profile is static.** It is not updated after learning, so a device that legitimately changes behaviour needs its profile rebuilt. Updating it from live traffic would let a slow attacker teach it their endpoints.
- **Real devices.** All of this is on traffic this project generated (simulated and containerised).

## Reproduce

```
python -m experiments_ae.lab_profile                      # simulated lab + container capture; writes artifacts/profiles_lab.json
python -m live.lab_run --split test --speed 400 --novelty-k 3 --profiles artifacts/profiles_lab.json
BCFL_DOCKER_SCHEDULE=lowrate python -m live.docker_lab run --minutes 16   # then, with the capture in docker/capture:
python -m experiments_ae.docker_lowrate
```

`experiments_ae.docker_lowrate` rebuilds `data/dockerlab` from whatever is in `docker/capture`; the nominal capture is in `docker/capture` and the low-rate one is kept as `docker/capture_lowrate` (and `data/dockerlab_lowrate`).
