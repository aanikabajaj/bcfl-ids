# Real-device test

Captures a real device's traffic on your own network, turns it into the project's 115 features and scores it. Use only on your own devices and network. `captures/` is ignored by git.

Steps (phone camera: DroidCam app on each phone, same router as the laptop):

1. `hold_stream.py`: keeps a phone's DroidCam stream open so it sends steady camera traffic to this laptop.
   `python -m real_device.hold_stream --url http://<phone-ip>:4747/video --seconds 3600 --out real_device/captures/<name>/<phone>`
2. `capture.ps1`: starts and stops a Windows `pktmon` capture of the phones' packets (run as administrator; default IPs are the two phones, change `-PhoneIp`).
   `powershell -ExecutionPolicy Bypass -File real_device\capture.ps1 -Action start -Name <name>` ... `-Action stop -Name <name>`
3. `strip_capture.py`: run by the stop action. Converts the Wi-Fi frames to Ethernet, drops the duplicate copy `pktmon` records, keeps only packet headers and real sizes, so no picture data is stored. `pcaplite.py` reads the result.
4. `make_features.py`: one feature extractor per phone over the capture, keeping one row in ten.
5. `fit_eval_normal.py`: fits one detector per phone on the first half of the normal capture (saved in `artifacts/real_models/<phone>`), counts alerts on the unseen last 45%, and scores the same rows with the shared lab model for comparison.

First result (9 December 2026, one hour, two phones): own detectors about 2 alerts/hour (Android) and 7 (iPhone) on unseen normal traffic; the shared lab model flags nearly every row. See the results document and report section 10.19.

The air purifier was tried: its traffic goes through a second laptop's hotspot, which could not be captured without that laptop's administrator access.

## Live run and attacks (9 December 2026)

6. `live_capture.ps1`: near-real-time capture in 10-second pieces (run as administrator, leave it open; create `captures/<name>/STOP` to end it).
7. `edge_run.py --chunks ...`: the project's own live detector (`live/edge.py`), reading each piece as it appears. Fixed a real bug first: pktmon's stop/restart between pieces leaves a ~1-second gap with no capture, which the detector's decayed statistics read as a pause in the phone's traffic, alerting at nearly every piece boundary (77 false alerts in a 15-minute check). The fix (`Runner.start_piece`/`end_piece`) removes each piece's measured gap from the detector's clock before scoring it; 0 false alerts in the same 15-minute check afterwards.
8. `attacks.py`: three mild attacks from this laptop against the user's own phones only (port scan, request flood, small UDP burst), with start/stop times logged for truth.

Result (corrected after a closer look at the raw alert episodes, not just the alert count): Android caught both of its own attacks (scan, flood) in both runs, each with a realistic 23-25 s delay, with the alert lasting far longer afterwards than the attack itself - a real effect of the slowest decayed feature's ~100 s memory (N-BaIoT/Kitsune's lambda=0.01/s), not a new false alarm.

The iPhone's attacks remain unresolved after a second, deliberately spaced-out run: it again entered long alert episodes unrelated to any attack (one starting 28 s before its own port scan, another starting 50 s before the flood, both driven by the same packet-size correlation features as the first run's episode). This is now a reproduced pattern across two runs, most likely because its threshold (fit_eval_normal.py, quantile 0.9995 on one hour of normal traffic) doesn't cover a real swing in those features over longer stretches. The next step is refitting the iPhone's own detector (a higher quantile, or a longer/more varied normal capture), not another timing-based repeat. See report section 10.20 and the results document for the full detail.

Android now also federates a real round through the live dashboard ("real phones" mode, `live/real_engine.py`): the project's own trust gate, ledger, signing and (locally, without an IPFS node) file store, starting from Android's own fitted model, replayed on its own captured attack-run traffic - 13 rounds, 11 accepted, end-of-run re-check passed with 0 disagreements. See report section 10.21 and the results document; screenshots are under `real_device/screenshots/`.

Android's updates are also proved in zero knowledge now, live, with the faster native prover: 11 rounds, all 11 proved, re-check verified all 55 proof chunks again with 0 problems. Screenshot: `real_device/screenshots/dashboard_zk_proof.jpg`.

Android's federation now runs against a **real chain and a real IPFS node**, not the fallbacks: `real_device/start_backing.py` starts a local Hardhat chain with the `TrustLayerBatch` contract already deployed, and a private IPFS node with no network access, reusing the project's own `scripts/start_demo.py`. Checked independently of the dashboard's own report: queried the deployed contract for `modelHash(1)` directly (matched exactly) and fetched the stored model's bytes from IPFS by its content address (76,364 bytes, matching). End-of-run re-check: 13 rounds, 0 disagreements, ledger read from the chain, 105 of 105 files on IPFS (0 local fallback), all 13 zero-knowledge proofs verified again. Screenshot: `real_device/screenshots/dashboard_real_chain_ipfs.jpg`.

(The phone's Wi-Fi address changed since the first run, from `192.168.1.14` to `192.168.1.7`; updated in `live/real_source.py`.)

A chain contract now also verifies Android's zero-knowledge proofs itself (`AlignProofRegistry.sol`/`AlignVerifier.sol`, reused unchanged; only `chain_rpc` needed passing through). Checked independently: `resultOf(round, device)` on the deployed registry returned `recorded`/`size_ok`/`direction_ok` all `True`, matching the dashboard. 3,284,534 gas used. Screenshot: `real_device/screenshots/dashboard_zk_on_chain.jpg`.

(Pointing a run explicitly at the older `live2` capture found zero Android packets: it was made under the phone's old address `192.168.1.14`, before the IP change, so the current mapping doesn't recognise it - not a bug, just a reminder an IP change only applies going forward.)

The iPhone stays on its own model, outside federation (by design: a device whose normal traffic the shared model cannot separate from attacks). Left: a real blockchain network beyond the local chain used here.

## A third real device: an Amazon Echo (13 December 2026)

A voice assistant, not a phone: it talks directly to Amazon's cloud, never to this laptop, so this laptop's own `pktmon` capture was useless for it (the same problem the air purifier ran into). Solved with a second laptop (with its own admin access this time) hosting a Mobile Hotspot; the Echo re-paired onto it through the Alexa app, and `pktmon` ran directly on that laptop (the hotspot's own gateway, so no cross-network routing needed). Its own attacks run as plain PowerShell on that laptop too, not `real_device/attacks.py`, since the project isn't installed there.

Found and fixed a real bug: the phones' alert rule (vote over the last 2 seconds / 800 rows) assumes 1,000+ packets/s; at the Echo's ~20 packets/s it could never reach enough rows to vote at all. Switched to a plain row-count vote (20 rows), added as a `SPARSE_DEVICES` override in `fit_eval_normal.py`. A second bug surfaced while fixing the first: `save_own`'s own `window=80` default silently overrode the fit's actual window, so the override never reached the saved model until that was passed through explicitly too.

Baseline (45 min): 0 false alerts in the unseen test window. Attacks (scan, flood to port 443, UDP burst): scan caught (46s), UDP caught (19s), flood **not caught** - genuinely zero anomalous rows, not a vote artifact. See report section 10.22 and the results document.

**The flood miss, followed up (13 December 2026):** the first guess (port 443 is already normal) was wrong. A same-rate flood to an unfamiliar port (8443) was *still* not caught - 0 flagged rows, same as the original. A same-port flood at ~3.4x the rate *was* caught, robustly. Rate relative to the device's own background traffic density is what decides it, not which port is targeted - a real limit of the row-count vote on a device this quiet.

### Alexa given the same walkthrough as Android (13 December 2026)

Federation is now generic (`live/real_engine.py`'s `federate_device`, no longer hardcoded to Android): any real device with its own fitted model can join a federated round, picked from the dashboard's device dropdown. Alexa's 45-minute baseline capture, replayed: 2 rounds accepted (model v1->v3), both signed, both hash-checked against the real chain, both proved in zero knowledge - independently confirmed via `AlignProofRegistry.resultOf()` and the chain ledger's `modelHash()` directly, and the model bytes fetched from the real IPFS node (76,364 bytes). End-of-run re-check: 0 disagreements.

Two more real bugs found and fixed along the way:
- `real_source.make_agents()` (the ordinary, non-federating scoring path) hardcoded the phones' vote for every device, which would have silently undone the Alexa vote fix the moment it ran through the live dashboard rather than the offline script. Fixed to use each device's own saved vote.
- A capture replayed all at once (a finished file, not a live one) can race far ahead of a federated round's own background computation; `fed.drain()` waited for a round to finish but discarded its result, so a round that completed exactly as the replay ran out of pieces silently vanished. Fixed by polling instead of draining, so the normal completion path always records it.

See report section 10.23 and the results document. Two screenshots confirm both halves through the actual dashboard, not just offline scripts: `real_device/screenshots/dashboard_alexa_attacks.jpg` (the scan and UDP burst caught live, with explanations and the delay table; flood at 0.0% flagged) and `real_device/screenshots/dashboard_alexa_federation.jpg` (a round checked against the real chain, with a zero-knowledge proof).
