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
| **23,819, one proof (the whole update)** | 675,971 | **17.3 s** (witness 0.8 s) | **1.8 GB** | 0.5 s | 803 bytes | 326 MB |

The single full-size proof needs a setup file of size 2^20. Building it takes about 37 minutes, and the step that makes it usable
("prepare phase 2") takes **1 h 50 min** on this laptop (all cores). The key for the full circuit then takes 90 s plus 65 s for the
contribution.

**Correction.** An earlier version of this document said the full proof could not be obtained because the key step ran 4.5 hours with
no result. The cause was not the size of the circuit. The 2^20 setup file was **incomplete**: its "prepare phase 2" step had been
interrupted, leaving a file of full size without its last sections (13 to 15), and snarkjs hangs on such a file instead of
reporting an error (even a 1,000-number circuit hung on it, against 10 s with a good file). It was rebuilt, and
zk/scripts/check_ptau.cjs now refuses an incomplete file in uild.ps1 and un_size.ps1. Chunking (six proofs of up to 4,000
numbers) is therefore not needed for feasibility; it is still what the federation integration below uses, because its key is
small (52 MB against 326 MB) and the proofs run in parallel.
## Checks that it rejects cheating

Witness generation is refused for: an update longer than the bound, a number outside 16 bits (40000 and -40000), and a huge value
meant to wrap around the field. A valid proof stops verifying if the claimed bound is changed or if another update's commitment is
substituted (one chunk's proof against another chunk's commitment).
Checked again on the full 23,819-number circuit: witness generation is refused for a bound one below the squared length, for 40000, for 2^100,
for half the field and for -40000 written as a field element; an exact bound is accepted; the proof stops verifying with the bound or the
commitment changed.

## What this does and does not give

- **No privacy gain against this server**, which receives the full update in order to average it. The use is for a party that must not
  see the update, such as an auditor or a contract that checks the size rule.
- **It covers size only**, not direction or honest training. An attacker within the limit passes. A per-chunk bound is also a different,
  stricter claim than one bound on the whole update.
- **The commitment is Poseidon, not the SHA-256 used on the ledger.** To tie a proof to the stored update, whoever sees the update must
  recompute the Poseidon commitment from it and compare. This is not built.
- **The setup file here is for testing only.** It was made on this laptop by one contributor (the author of the test). A real system needs a
  public ceremony, for example a published file of about 1 GB, which was not downloaded.
- Done afterwards (see the next section): an on-chain verifier, the link to the stored update, and a run inside the separate-programs system. Still not done: the gate's own relative test (norm against the median) as one proof, and the live system, Flower and fog.
- `npm audit` reports 3 high-severity warnings in a dependency of snarkjs (a crash on crafted input); the tool only reads local files here.

## Reproduce

```
.\.venv\Scripts\python.exe zk\scripts\make_chunks.py 4000 zk\build\chunks
powershell -File zk\scripts\run_size.ps1 -N 1000 -Power 16
```

`tools\circom\circom.exe` and `zk\node_modules` are not in the repository.

## Integration into the separate-programs system (`--zk`)

`python -m distributed.run --rounds 2 --zk [--zk-mode single|chunks] [--zk-chain --chain http://127.0.0.1:8545 --ipfs]` (needs
`zk/scripts/build.ps1` first). `--zk-mode single` is the default: **one proof per update, covering all 23,819 numbers**. `chunks` is the
earlier layout (six proofs of up to 4,000 numbers, a 52 MB key instead of 326 MB); everything below holds for both unless it says otherwise.

1. Devices send their updates as before. The server picks a rounding **step** (99.9% of numbers fit 16 bits) and a **bound**,
   `--zk-ratio` (default 4) times the median device's squared length. With the single proof that is exactly the gate's size rule (its
   norm ratio of 2, squared); with chunks it is that rule applied chunk by chunk, a stricter and different claim.
2. Each device rounds its update with the server's step and proves it is within the bound (chunks: cut into 4,000-number pieces, the last
   padded with zeros, one proof each). A device whose update is too long cannot make a proof.
3. The server verifies the proofs, **recomputes every chunk's commitment from the update it received** (a small circuit that only
   commits), and records step, commitments, bounds and the proofs' hashes in the verdict record, which is hashed onto the ledger.
4. With `--zk-chain`, `NormProofRegistry` verifies each proof **on chain** (generated `NormVerifier`) and keeps commitment and bound.
5. The outsider audit re-verifies every stored proof, checks it against the record and against the update on the ledger, and reads the
   registry. Updates that could not be proved are listed, not failed.

Measured with the **single proof** (9 devices, two provers at a time, attackers 1, 4 and 7 sending reversed updates, 2 rounds, chain and
IPFS): the 6 honest device-rounds were proved, the 6 attacker device-rounds could not be, the contract verified all 12 proofs, the
re-check and the outsider audit passed, and the whole run took 418 s. Registry gas was **3.83 million for 12 proofs, 319,000 each**, so
a device-round costs 319,000 gas instead of the 1.55 million of six chunk proofs. A one-round test with the same attackers takes about 5.5
minutes either way (chunks: 323 s, single: 327 s), because the time is dominated by training, startup and the provers waiting for each other.
Honest devices stayed within the bound in the second round at the default ratio.

Earlier measurement, chunk layout (`--zk-mode chunks`):Measured (9 devices, two provers at a time): about 130 s per round for the proofs, against a few seconds without. With attackers 1, 4, 7
sending reversed updates, they could not prove their updates, the other six did, and the contract verified 72 chunk proofs for
**18.6 million gas in all**, about 258,000 per proof, 1.55 million per device and round. A single proof checks on chain for 319,000 gas.

### Limits of the integration

- The proofs are **evidence, not a gate**: an update without a proof is recorded as unproven, but still goes through the gate as before.
- **No privacy gain in this system.** The server receives the update, and the update is kept in plaintext in the store for the re-check;
  the audit uses it to recompute commitments. The proofs only let a party who does not see updates check the bounds and commitments.
- The **bounds are chosen by the server** (from the median of the updates it received). A proof shows an update fits what the server
  declared, not that the declared bound is sensible. The step is the server's too, so a device cannot shrink its numbers by choosing one.
- Only the direct (`proposed`) mode; not fog, not the live system or the Flower run.
- The single proof is built for **exactly this model's 23,819 numbers** (a test checks it against the detector). A different model
  needs a new circuit, key and verifier. The verifier contract is `SingleNormVerifier` (the same `NormProofRegistry` serves both layouts).
- The setup file and the verification key in `NormVerifier.sol` are from a **single-contributor test setup**. Rebuilding the key means
  exporting the verifier and the test fixture again (`zk/scripts/build.ps1`, `make_fixture.py`). The verifier is generated by snarkjs under GPL-3.0.
- 16-bit rounding with clipping: the proof is about the rounded, clipped update.