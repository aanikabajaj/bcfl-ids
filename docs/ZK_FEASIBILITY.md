# Zero-knowledge feasibility: can a device prove its update is within a size limit?

Branch `zk-feasibility`; code in `zk/`. Tools: Circom 2.2.3 (official release, checked against its published SHA-256) and snarkjs 0.7.6 with
circomlib 2.0.5, Groth16 on BN254. All figures are from one Windows laptop with 15 GB of memory.

## The claim

"The update I hold has squared length at most `bound2`", where `bound2` is public, for an update committed to with a Poseidon hash.
The update is rounded to 16-bit integers (the scale is chosen so 99.9% of values fit, the rest are clipped). Each number is range-checked,
so the sum of squares cannot wrap around the field. `zk/circuits/norm_bound.circom`.

## Results (a real update from the demonstration data)

| Numbers | Constraints | Prove | Peak memory | Verify | Proof | Setup key |
|---|---|---|---|---|---|---|
| 1,000 | 29,597 | 1.9 s | 1.1 GB | 0.6 s | 805 bytes | 13 MB |
| 4,000 | 113,993 | 3.8 s | 2.0 GB | 0.8 s | 807 bytes | 52 MB |
| **23,819, six chunks of up to 4,000** | 6 circuits | **20 s for all six, including witnesses and verification** | **2.0 GB** | 0.4 to 0.5 s each | 4,838 bytes in all | 52 MB |
| 23,819, one proof | 675,971 | not obtained | | | | |

The single full-size proof needs a setup file of size 2^20. Building it took about 37 minutes. The next step, making the proving key,
ran for **4 h 34 min on one core with no result** and was stopped. It is not known whether it would have finished. Chunking avoids it.

## Checks that it rejects cheating

Witness generation is refused for: an update longer than the bound, a number outside 16 bits (40000 and -40000), and a huge value
meant to wrap around the field. A valid proof stops verifying if the claimed bound is changed or if another update's commitment is
substituted (one chunk's proof against another chunk's commitment).

## What this does and does not give

- **No privacy gain against this server**, which receives the full update in order to average it. The use is for a party that must not
  see the update, such as an auditor or a contract that checks the size rule.
- **It covers size only**, not direction or honest training. An attacker within the limit passes. A per-chunk bound is also a different,
  stricter claim than one bound on the whole update.
- **The commitment is Poseidon, not the SHA-256 used on the ledger.** To tie a proof to the stored update, whoever sees the update must
  recompute the Poseidon commitment from it and compare. This is not built.
- **The setup file here is for testing only.** It was made on this laptop by one contributor (the author of the test). A real system needs a
  public ceremony, for example a published file of about 1 GB, which was not downloaded.
- Not done: an on-chain verifier, the link to the gate's relative size test (norm against the median), and any run inside the federation.
- `npm audit` reports 3 high-severity warnings in a dependency of snarkjs (a crash on crafted input); the tool only reads local files here.

## Reproduce

```
.\.venv\Scripts\python.exe zk\scripts\make_chunks.py 4000 zk\build\chunks
powershell -File zk\scripts\run_size.ps1 -N 1000 -Power 16
```

`tools\circom\circom.exe` and `zk\node_modules` are not in the repository.
