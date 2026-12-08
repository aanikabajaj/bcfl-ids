# Devices, fog nodes and the server as separate programs

```powershell
python -m distributed.run --rounds 5
python -m distributed.run --defence fog --attack sign_flip --attackers 1,4,7
python -m distributed.run --chain http://127.0.0.1:8545 --ipfs   # start the chain and IPFS node first
```

Nine device programs, three fog programs for the fog defence, and one server talk over this computer's loopback network.
Each device reads only its own rows, makes its own key and signs only what it computed. The server sees statistics,
updates and signatures. Afterwards the run is audited from the ledger, the stored files and the addresses the devices
published. `tests/test_distributed.py` checks that the records and models are the same as the in-process simulator's.

## What this does not show

- One computer, not separate machines. The links are plain TCP on the loopback address: nothing is encrypted, and a program
  could connect first under a device's number (the audit then reports that the key is not that device's).
- The published addresses are files in a folder on the same computer. In a deployment they must reach the auditor by a way
  the server cannot write to.
- Fog nodes hold no key and are assumed honest; the re-check catches verdicts that do not follow from the stored updates.
- A fog node (or the server) could throw an update away. The re-check already reports a device missing from a round; each device also keeps its own signed note of what it sent (`published/updates/`), so the re-check can say that the update was sent and not recorded, rather than never sent. The note cannot show when it was written (a device could write one afterwards to blame the server), it needs the auditor to get it from the device, and it does not put the lost update back. Two attackers among one fog node's three devices still control that node's gate.
- With --zk, devices also prove their updates' size in zero knowledge: one proof per update, or `--zk-mode chunks` for proofs of 4,000 numbers each, or `--zk-mode align` for proofs of size and direction (direct or `--defence fog`; add `--zk-enforce proof|rules` to leave out updates the proofs do not admit; see docs/ZK_FEASIBILITY.md). Each device signs the proofs it hands in and publishes its own copy under `published/proofs/`, which the audit checks against the server's records. With `--chain`, `--zk-receipts` makes each device post the hash of its proofs to the chain first, so the audit can tell a dropped proof from a late one. `--zk-prover native` uses the faster rapidsnark prover in a container (see docs/ZK_FEASIBILITY.md for what it needs). `--recheck --run-dir <dir>` audits a saved run again (add `--allow-test-keys` for a run made with the old test keys). `--defence fedavg` (or `median`, `trimmed`, `multikrum`) runs the server without a gate, so that the proofs alone decide who is aggregated.
- Only the proposed and fog defences, without the 8-range, shared-fog-reference or copy-check options.
- Only attacks a device can carry out alone. The crafted attacks need every honest update, and random weights shares a
  random generator between attackers.
- The demonstration data by default (`--data` takes any file laid out like it). The dashboard does not start these runs.
- Proof runs saved in a folder under `runtime/` (use `--run-dir runtime\<name>`) appear on the dashboard's **Proofs** tab, which shows each
  device's result and can audit the run again. A run that used a chain can only be audited while that chain is running.
