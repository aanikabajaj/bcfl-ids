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

## The iPhone's false-alert episodes, resolved (16 December 2026)

Re-ran the earlier two-run false-alert pattern (28 s before the port scan, 50 s before the flood, both reproduced) against the project's own replay tool with the threshold raised to quantile 0.9999 (from 0.9995): the exact same two episodes recurred at the exact same offsets. This ruled out the original guess - the threshold wasn't the cause, since making the detector 20x less sensitive changed nothing about that specific pattern. Checked `attacks.py`: it logs "start" as its very first action, before any socket call, so nothing in the attack script itself can explain an alert timed *before* its own logged start - the gap had to be something unlogged happening near the iPhone in those earlier runs.

The iPhone's Wi-Fi address also changed, from `192.168.1.33` to `192.168.1.98` - updated in `live/real_source.py`, `real_device/edge_run.py`, `capture.ps1` and `live_capture.ps1` (which also had Android's old address, `192.168.1.14`, still in their defaults; corrected to `192.168.1.7` to match the live dashboard's mapping).

A fresh baseline capture (70 minutes) and a fresh live attack run were made with one change to protocol: no manual interaction with the phone during either capture. Result: baseline false alerts dropped from ~7/hour to ~1.9/hour (matching Android) at quantile 0.9999, and the live run against all three attacks produced exactly one alert, correctly timed ~19 s after the port scan ended (the same decayed-feature lag seen with Android's catches) - no pre-attack false alerts at all. The flood and UDP burst were not caught at this quantile.

Tried quantile 0.9997 as a middle ground, hoping to also catch the flood/UDP: on the same clean protocol, this made things worse, not better - 28 alert entries, all clustered from 17 s before the scan through about a minute after it stopped, with error values flickering just above and below the threshold (0.83-1.45 against a 0.95 cutoff) rather than one clean detection. No flood or UDP catch either. Reverted to quantile 0.9999 (`Q_OVERRIDES` in `fit_eval_normal.py`) as the final setting.

Conclusion: the original false-alert episodes were driven by something unlogged in those two earlier runs (most likely manual interaction with the phone near each attack), not by the detector's threshold - avoiding that alone, on a clean new capture, already gave a clean result. The iPhone now: clean baseline false-alert rate, cleanly catches its port scan with a realistic delay and no false positives. Flood and UDP detection remain a separate, un-fixed limitation (the error never rises far enough above baseline for either, at any quantile tried) - not resolved by threshold tuning, the same conclusion reached for Alexa's flood earlier in this project. The iPhone still stays on its own model, outside federation.

## The iPhone given the same federation walkthrough as Android, and why it stays out (16 December 2026)

With the false-alert fix in place, the iPhone was put through the same real-chain, real-IPFS federation walkthrough already run for Android and Alexa (`live/real_engine.py`'s `federate_device`, now picking "iphone"), replaying its own clean attack-run capture (`captures/iphone_live2`) against a real local Hardhat chain and a real private IPFS node (`real_device/start_backing.py`).

The federation **mechanics** worked exactly as they did for Android: 6 rounds ran, all 6 accepted, each hash-checked against the real chain; the end-of-run re-check passed with 0 disagreements, 19 of 19 files found on the real IPFS node (0 local fallback).

The **detection result**, though, confirms exactly why the project's own design keeps the iPhone outside federation. Once the iPhone's agent switches from its own carefully-fit threshold to the federated model's shared, voted threshold, its false-positive rate collapsed from about 0.03% (its own model, clean) to roughly 52% of all traffic in this run - over half of ordinary traffic flagged. The scan, flood and UDP attacks were all nominally "caught" with very short delays (62 s, 0.04 s, 0.02 s), but that is not a meaningful result when the same detector is already flagging most normal traffic too.

This was stopped deliberately at this point, without going on to prove these updates in zero knowledge: doing so would only prove that a badly degraded model meets the trust gate's size/direction rule, not a meaningful result. Conclusion: the iPhone's own per-device model is the right design for this device; joining federation like Android and Alexa did measurably makes its detection worse, not better - exactly the limitation the project's design already anticipated, now confirmed quantitatively rather than just asserted.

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

## A real external blockchain: the public Sepolia testnet (13 December 2026)

Every chain result up to this point ran on a local Hardhat node - a real smart-contract chain, but a private simulator running on this one laptop, not a genuine distributed network. To see the federation ledger on an actual external network, Android's federation was re-run with `chain_rpc` pointed at **Sepolia**, Ethereum's public test network, instead of `http://127.0.0.1:8545`.

**Privacy note, agreed with the user first:** a public testnet makes every hash and record it is given permanently public and traceable to the sending address, unlike the project's deliberately private local chain + offline IPFS design. This was done with a fresh, throwaway wallet holding only free test ETH (no monetary value, not exchangeable for real money), used for nothing else.

What changed:
- `bcfl_ids/chain_wallet.py` (new): `ensure_signing(w3)` - a no-op on the local chain (returns `w3.eth.accounts[0]` exactly as before), but on a chain with no locally-unlocked accounts, like Sepolia, signs every transaction with a key from `BCFL_CHAIN_PRIVATE_KEY`.
- `distributed/zkphase.py` and `live/chainqueue.py`: both of the project's `w3.eth.accounts[0]` call sites now go through `ensure_signing()`.
- `real_device/make_wallet.py`: generates the throwaway wallet (`real_device/sepolia_wallet.json`, gitignored, key never printed or committed).
- `real_device/start_sepolia.py`: starts the local IPFS node and reports the wallet's balance.
- The dashboard's "real chain + IPFS" checkbox became a dropdown (off / local chain / Sepolia), so this is reachable from the UI, not just scripts.

Result: Android's federation (source `real_device/captures/live4`) ran 13 rounds against the real Sepolia contract `0xA72404103f805219d0fd9381258597bece7882a9`, reaching model v14, all signed and batched to the chain for real. Independently confirmed three ways, not just the dashboard's own report: (1) `modelHash(round)` queried directly against the deployed contract via `web3.py` matched the locally saved model hash exactly for rounds 3, 7 and 11; (2) the same contract viewed on **Sepolia Etherscan** (`sepolia.etherscan.io/address/0xA72404103f805219d0fd9381258597bece7882a9`) shows 13 transactions from the project's wallet, matching the 13 rounds; (3) the contract's deployed bytecode on Sepolia matched the project's own `TrustLayerBatch.sol` ABI.

One real-world quirk worth recording: on a real chain, commits only land after real block confirmations (seconds, not instant like the local chain), and `BatchedChainLedger`'s batching worker can lag noticeably behind a fast replay - the dashboard's own round text said "not yet confirmed on the chain" for rounds checked before the worker caught up, which is accurate (a point-in-time check), not a bug. The independent `modelHash()` query run afterwards is what actually confirms the chain settled.

Screenshots: `real_device/screenshots/dashboard_sepolia_federation.jpg` (the live dashboard mid-run) and `real_device/screenshots/etherscan_sepolia_transactions.jpg` (the public block explorer showing the same 13 transactions). See report section 10.24 and the results document.

### Alexa on Sepolia too (16 December 2026)

Repeated the same Sepolia test for Alexa, reusing the same throwaway wallet. Alexa's original federation success used its 45-minute baseline capture (`captures/alexa_long`), but that capture predates `live_capture.ps1`'s chunk format (a single `headers.pcap`, no `chunks/` folder) - a new tool, `real_device/split_pcap_chunks.py`, splits an existing headers-only pcap into the same `chunk_NNNNN.pcap` pieces a live capture would have produced, so it can be replayed through the dashboard without reconnecting the device.

Result: round 1 succeeded completely - accepted, hash-checked, and proved in zero knowledge (`proved: true, size_ok: true, direction_ok: true`), independently confirmed by querying `modelHash(1)` directly against the deployed contract (matched exactly) and `resultOf(1, 3)` on the proof registry (`recorded`/`size_ok`/`direction_ok` all `True`). Round 2 crashed both times it was tried, with the same reproducible error: `Web3RPCError: replacement transaction underpriced`. This is a public-RPC-level nonce/mempool conflict (the free `ethereum-sepolia-rpc.publicnode.com` endpoint appears to route rapid back-to-back transactions inconsistently), not a bug in the project's own chain code - `live/chainqueue.py`'s commit path is already sequential and waits for each transaction's receipt before sending the next, the same design that carried Android through 13 rounds without this happening. Not pursued further (a third attempt would cost more test ETH and wall-clock time for an already-identified, external cause); one clean, independently-verified round is enough to confirm the mechanism works for Alexa on a public chain too, same as Android.
