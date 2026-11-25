# What the paper and report say, against what the repository now does

I could not re-read the two PDFs in this session (they are not in the project folders), so this list comes from my first reading of them and from the code. It is a checklist for the authors, not a rewrite. Attach the PDFs again and I will edit the exact sentences and tables.

## Claims the code does not support (as of the first reading)

| Topic | Status in the repository | Suggested wording |
|---|---|---|
| IPFS for storing models or records | Not implemented. Model versions are files in `artifacts/registry/`; hashes of models and trust records are anchored on the local chain (`TrustLayer.sol`, `TrustLayerBatch.sol`). | Say "content hashes on a local EVM chain"; drop IPFS or mark it future work. |
| Fog gates / fog nodes | Not implemented. The "edge agent" (`live/edge.py`) runs on each device's gateway; the coordinator is one process. | Describe the edge agent and the single coordinator; mark fog tiers as future work. |
| "Re-check" step | Not implemented as described. There is a trust gate, reputation and trimmed mean per round. | Describe what exists. |
| Detection by a supervised classifier at 99.9% | True for the original classifier on the recorded data, but the headline rests on an easy task and on frozen vectors (`gafgyt_tcp`, `gafgyt_udp`: about 99.9% of rows are one vector per device). | Report with and without the frozen families (see `docs/RESULTS_AE.md`). |
| Robust up to 3 malicious clients | Holds for the classifier in the simulation. For the benign-only autoencoder it fails against data poisoning (`label_flip`, `adaptive_gate`) at 3 of 9 clients (`docs/RESULTS_AE.md`); in the live lab with only five participants it fails when 3 of 5 are compromised (`docs/RESULTS_LAB.md`). | State the attack types and the number of clients the claim covers. |
| Real-time operation | The original demo replays recorded rows. The new live path scores packets from a simulated lab and from a container lab in real time (median 7 ms from arrival to verdict, one Python thread). | Say "real-time on simulated and containerised traffic"; real devices are not yet tested. |

## Numbers that changed or are new

- Autoencoder on N-BaIoT (test split, 1,412,554 rows): AUC 0.992, detection 100%, false positives 1.19%; leave-one-device-out false positives up to 17%.
- Lab (simulated): AUC 0.958, detection about 68%, false positives 1.65%, about 15 false alerts per device per hour; low-rate attacks mostly missed.
- A model trained on the dataset flags about 92% of normal lab traffic: models must be trained where they run.
- Live federated learning on the stationary lab did not improve detection and slightly raised false alarms.
- Chain: one transaction per round instead of eleven; rounds no longer wait for the chain.

## Things the report should not claim

- That the packet extractor reproduces the 2018 N-BaIoT features. The dataset ships no raw packets, so this cannot be checked.
- That lab results describe real devices.
- That live federated learning improves detection. The finished 24-hour soak (`docs/RESULTS_LAB.md`) shows the opposite on the stationary lab: federated detection about 2%, frozen model about 66%.

## After the soak

- The cause of the federated failure was contamination of local training by missed attack traffic, not the threshold vote. With the drift gate on, federated rounds match the frozen model on stationary traffic; no drift was found where federation helps. Details and measured safeguards: docs/FIXES_AFTER_SOAK.md.
- The trusted-data check rejects sign-flip and scaling updates even when 3 of 5 participants are compromised (honest rejections 0%), but not random-noise or evade updates. It needs a small trusted set of normal rows at the coordinator.

