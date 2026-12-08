# Zero-knowledge feasibility: can a device prove its update is within a size limit?

Branch `zk-feasibility`; code in `zk/`. Tools: Circom 2.2.3 (official release, checked against its published SHA-256) and snarkjs 0.7.6 with
circomlib 2.0.5, Groth16 on BN254. All figures are from one Windows laptop with 15 GB of memory.

## The claim

"The update I hold has squared length at most `bound2`", where `bound2` is public, for an update committed to with a Poseidon hash.
The update is rounded to 16-bit integers (the scale is chosen so 99.9% of values fit, the rest are clipped). Each number is range-checked,
so the sum of squares cannot wrap around the field. `zk/circuits/norm_bound.circom`.

## Results (a real update from the demonstration data)

This first table was measured with the earlier test keys. The figures for the current keys follow it.

| Numbers | Constraints | Prove | Peak memory | Verify | Proof | Setup key |
|---|---|---|---|---|---|---|
| 1,000 | 29,597 | 1.9 s | 1.1 GB | 0.6 s | 805 bytes | 13 MB |
| 4,000 | 113,993 | 3.8 s | 2.0 GB | 0.8 s | 807 bytes | 52 MB |
| **23,819, six chunks of up to 4,000** | 6 circuits | **20 s for all six, including witnesses and verification** | **2.0 GB** | 0.4 to 0.5 s each | 4,838 bytes in all | 52 MB |
| **23,819, one proof (the whole update)** | 675,971 | **17.3 s** (witness 0.8 s) | **1.8 GB** | 0.5 s | 803 bytes | 326 MB |

**With the current keys** (one proof each, a random update of normal values; proof size is the JSON of the proof with its public numbers,
so it is not comparable with the column above; peak memory and the 1,000-number circuit were not re-measured):

| Circuit | Prove | Verify | Proof and public numbers | Proving key |
|---|---|---|---|---|
| size, 4,000-number chunk | 2.3 s | 0.30 s | 865 bytes | 52 MB |
| size, all 23,819 numbers | 16.0 s | 0.35 s | 865 bytes | 326 MB |
| size and direction, 4,000-number chunk | 4.5 s | 0.33 s | 981 bytes | 106 MB |

The times for building the setup below are from the earlier test setup; the current keys start from a downloaded public file instead.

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
- **The setup used for the measurements in this first test was for testing only**, made on this laptop by one contributor. The keys have
  since been rebuilt from a public ceremony's file, with a second contributor; see "The setup" below.
- Done afterwards (see the next section): an on-chain verifier, the link to the stored update, and a run inside the separate-programs system. Still not done: the gate's own relative test (norm against the median) as one proof, and the live system, Flower and fog (all three added later, see below).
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
earlier layout (six proofs of up to 4,000 numbers, a 52 MB key instead of 326 MB). `align` (below) proves size **and direction**. What follows
describes `single` and `chunks`; `align` has its own section.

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
re-check and the outsider audit passed, and the whole run took 381 s. Registry gas was **3.83 million for 12 proofs, 319,000 each**, so
a device-round costs 319,000 gas instead of the 1.55 million of six chunk proofs. The same two rounds with chunks took 377 s, so the two
layouts take about as long.
Honest devices stayed within the bound in the second round at the default ratio.

**Eight rounds** (demo data, 9 devices, attackers 1, 4 and 7 sending reversed updates, single proof, no chain; 1,398 s): all 48 honest
device-rounds were proved and all 24 attacker device-rounds could not be. The honest devices' squared length never exceeded 1.16 times
the median's (largest over all rounds), against a bound of 4.0; the attackers' was at least 5.09. So at ratio 4 there was a clear gap on
this data and these attacks. This is the size proof alone: an attack that keeps its size passes it, which is what `--zk-mode align` below addresses. The bound is the gate's own
rule, so a data set with more spread between devices is a matter of the gate's calibration.

Chunk layout (`--zk-mode chunks`; 9 devices, two provers at a time, 2 rounds, chain and IPFS, 377 s). With attackers 1, 4, 7
sending reversed updates, they could not prove their updates, the other six did, and the contract verified 72 chunk proofs for
**18.6 million gas in all**, about 258,000 per proof, 1.55 million per device and round. A single proof checks on chain for 319,000 gas.

### Limits of the integration

- The proofs are **evidence, not a gate**: an update without a proof is recorded as unproven, but still goes through the gate as before.
- **No privacy gain in this system.** The server receives the update, and the update is kept in plaintext in the store for the re-check;
  the audit uses it to recompute commitments. The proofs only let a party who does not see updates check the bounds and commitments.
- The **bound is chosen by the server**, by the gate's own rule: (norm ratio 2 × the median update's length)², with 2% room for rounding
  (`--zk-ratio` overrides it). A device the gate accepts on size is therefore proved too, whatever the data; a data set that needs a larger
  limit needs a different gate calibration, not a separate proof setting. A proof shows an update fits what the server declared. The step is
  the server's too, so a device cannot shrink its numbers by choosing one.
- Devices talking to the server directly, or through fog nodes (below); not the dashboard simulator. The live system and the Flower run have them too (below). The dashboard's Proofs tab shows saved runs and audits them again; it makes no proofs.
- The single proof is built for **this model's 23,819 numbers** (a test checks it against the detector): a shorter update is padded, a longer
  one needs a new circuit, key and verifier. `chunks` and `align` take **any size** (see "Other model sizes"). The verifier contract is `SingleNormVerifier` (the same `NormProofRegistry` serves both layouts).
- The setup is trusted **only as far as its two contributors** (see "The setup" below). Rebuilding a key means
  exporting the verifier and the test fixture again (`zk/scripts/build.ps1`, `make_fixture.py`). The verifier is generated by snarkjs under GPL-3.0.
- 16-bit rounding with clipping: the proof is about the rounded, clipped update.


## Direction as well as size (`--zk-mode align`)

A size proof cannot see direction: an update that keeps its size and points the wrong way passes it. `align` closes that. The circuit
`zk/circuits/norm_align.circom` proves, for a committed update **q** and the committed round **reference m** (the coordinate median of the
round's updates, which is what the gate compares each update with), exactly three numbers: the squared length of q, the squared length of m
and the dot product of q and m. It contains **no comparison**. The rules are checked on those public numbers with plain integers, by the
server, by the outsider audit, and by the contract:

- size: squared length of q at most the bound, the gate's rule as above;
- direction: dot product positive and cos² ≥ 1/100, that is cosine ≥ 0.1 (the gate's `cos_min`), as `den²·dot² ≥ num²·|q|²·|m|²`.

A device that breaks a rule **can still make a valid proof**: it proves what it holds, and the numbers show that it fails, so it cannot
hide by failing to prove. The server sends the reference to every device (a coordinate median of everyone's updates; the gate already uses
it, and the server holds all updates anyway). The proofs are in chunks of 4,000 numbers, because the circuit is about twice as large per
number; the totals are the sums over the chunks, so nothing is lost against one proof. One proof for the whole update would need a 2^21 setup
file (about 1.4 million constraints), several hours to prepare, and was not built.

Contract `AlignProofRegistry` (verifier `AlignVerifier`): the oracle sets the round's reference commitments, bound and cosine threshold once;
`recordProofs` verifies every chunk proof, checks each one was made against that reference, adds up the numbers and stores the two verdicts.

Measured: circuit 231,849 constraints per 4,000-number chunk; a chunk proof takes about 4.5 s; the earlier test setup took about 25 minutes for
its 2^18 file and 45 s for the keys; on chain about 400,000 gas per chunk proof in a one-chunk test, and 45.1 million gas for 27 device-rounds of 6 chunks in the
real run (about 1.67 million per device-round).

**Real run** (demo data, 9 devices, devices 1, 4 and 7 flipping labels, 3 rounds, chain and IPFS, 1,091 s; an earlier run of the same kind took 850 s): all 27 device-rounds were proved and
162 chunk proofs verified on chain. The proof's verdict (size and direction) equalled the gate's verdict in **all 27 device-rounds**, and the
cosine computed from the proof's numbers matched the gate's cosine to three decimals. None of the 18 honest device-rounds was flagged. In
round 2 the three attackers kept a normal size (norm ratio 1.15 to 1.34) and pointed the wrong way (cosine 0.00 to 0.06): a size proof alone
would have passed them, the aligned proof showed the direction failure. In round 3 devices 1 and 4 were too long (ratio 2.1) and failed on size.
In round 1 the attackers were within both rules, as the gate also found. The re-check, the outsider audit and the contract all agreed.

Limits of `align`: it is evidence, not a gate (an update that fails a rule is recorded as outside the rules and still goes through the
gate as before); the cosine is computed on rounded 16-bit integers (it agreed with the gate's to three decimals here); the reference is the
server's, committed on chain, and the audit recomputes it from the stored updates; the setup is trusted only as far as its two contributors (below). Gate verdicts also include reputation and probation, which the proof does not.


## Fog mode (`--defence fog --zk`)

A fog node gates its three devices against each other, so the proofs do the same: **each group has its own rounding step, size bound and
reference** (the median of that group's updates), and its own copy of the checking contract. The fog node relays the bounds to its devices
and their signed proofs back; the server verifies them. The fog node checks nothing in this step and cannot forge a submission, and a
dropped one shows against the device's own published copy, whether the server or the fog node dropped it. Receipts, enforcement and the
audit work as in the direct mode; the audit checks each group against its own numbers and contract. The circuits and contracts are unchanged.

**What a group of three can and cannot see.** The reference is the median of only three updates, so an attacker's own numbers are part of it
and its direction can look acceptable even when its update is reversed. In a test on synthetic data the reversed update passed the direction
rule and was caught on size. This is the fog gate's own weakness, which the proof copies faithfully.

The server takes the groups one after another, so a round takes somewhat longer than the proving alone would need.

**Real runs** (demo data, devices 1, 4 and 7 attacking, `align`, `rules`):

- Label flipping, 3 rounds, chain, IPFS, on-chain checks and receipts (1,352 s): all 27 device-rounds proved, 162 chunk proofs, 46.8 million
  gas, audit valid, nothing dropped or late. The proof's verdict equalled the fog gate's in 27 of 27, no honest device-round was outside the
  rules, three attacker device-rounds were left out and the macro F1 was 0.615. The same run without proofs gave the same F1 in 17 s.
- Reversed updates, 2 rounds, in-memory ledger (771 s): all 18 device-rounds proved, the six attacker device-rounds were outside the size
  rule and left out, the verdicts equalled the gate's in 18 of 18, macro F1 0.639.

## Where the time goes

Measured per step for the `align` proofs, **with the laptop on battery**, so the absolute times are slower than elsewhere in this document:

- **Proving is the main cost**: about 10 s for one 4,000-number chunk, of which computing the witness is under 1 s. The prover is snarkjs
  (WebAssembly).
- **A native prover is several times faster** (rapidsnark v0.0.8, its Linux build run in a Docker container with no network, since there is
  no Windows build; laptop **plugged in**; one proof, median of three, from the same witness; each proof verified with the project's keys):

  | Circuit | snarkjs | rapidsnark |
  |---|---|---|
  | size, 4,000 numbers | 3.0 s | 0.63 s |
  | size, all 23,819 numbers | 25.2 s | 6.4 s |
  | size and direction, 4,000 numbers | 5.0 s | 1.45 s |

  The snarkjs times include starting Node and loading the key for every proof; starting the container (0.5 to 0.9 s) is not in the
  rapidsnark column, and neither is computing the witness (0.6 to 1.0 s).

  The federation uses it with `--zk-prover native` (default `snarkjs`): each device computes its witnesses in Node and proves all its
  chunks in one container. **Same run with both** (demo data, label flipping by devices 1, 4 and 7, 3 rounds, `align`, `rules`, receipts,
  on-chain checks, chain and IPFS; plugged in, one after the other): **378 s native against 1,141 s with snarkjs**, with the same verdicts,
  the same updates left out, macro F1 0.626 and a valid audit in both. It needs Docker running, an image with glibc and libstdc++ (the
  project's `bcfl-lab` by default, `BCFL_ZK_IMAGE` for another) and the release unpacked in `tools/rapidsnark/unpacked/` (from
  `github.com/iden3/rapidsnark`, `rapidsnark-linux-x86_64-v0.0.8.zip`, 2,055,979 bytes).
- **Commitments** took 4.8 s per update, because the whole witness was turned into JSON to read one value. Reading that value directly gives
  the same commitment in **1.5 s per update**.
- **Provers at once** (three chunks each): 11.3, 7.1, 6.0 and 5.7 s per proof overall with 1, 2, 3 and 4 processes. `--zk-slots` sets this
  (default 2, since each prover needs about 2 GB).
- Verifying six proofs takes 0.5 s, and preparing them for the contract 0.9 s.

The run times elsewhere in this document were measured before the commitment change and have not been re-measured.

## Other model sizes

The `chunks` and `align` proofs cover an update of any length: it is cut into pieces of 4,000 numbers, the last padded with zeros, and the
circuits, keys and contracts do not change. `tests/test_zk_sizes.py` runs the server's step with real proofs and the real contracts, then the
audit, for updates of **1,500 and 9,000 numbers** (three devices, random numbers, no training). The federation programs themselves still
train the fixed detector, so a different model needs model code, not proof code.

- **Fixed while doing this:** the audit checked the chunk proofs a record listed, but not that there was one for **every** chunk. A server
  that left a chunk out of the record (and of the on-chain call) would have passed. The audit now compares the count with the stored
  update.
- **`chunks` at awkward sizes:** each chunk has its own bound, so if the last chunk holds only a few numbers, an honest update can be
  refused on that chunk alone. `align` adds the chunks up before applying the rule and does not have this problem; prefer it for other
  sizes. At this model's size the last chunk holds 3,819 numbers.
- Proving time and gas grow with the number of chunks.

## In the live system and over Flower

Off by default. Both need `--verify`, because a proof is tied to the signed, stored update.

    python -m live.lab_run --model artifacts/ae_lab --split test --federate --verify --zk align --zk-enforce proof
    python -m bcfl_ids.flower_app --rounds 3 --verify --zk align --zk-enforce rules

- The same proof, verification and audit code as the separate-programs system (`distributed/zkphase.py`, `RoundProofs`). Live rounds work with direct calls and over the Flower bus; `--zk-chain` adds the verifier contract.
- The re-check at the end verifies the proofs, ties each one to the update and the record hash on the ledger, and replays the same exclusions.
- Live lab, 900 s of recorded traffic at 5x speed, safeguards off so rounds happen, `align` with snarkjs, everything on one laptop: 75 proofs verified, none missing, re-check valid. A round of 6 devices took 118 s against 2.2 s without proofs. Packet processing while a round ran: p99 56 ms against 8.5 ms (the proofs compete for the same processor; one run each). Rounds run beside packet processing, so detection continues, but the new model arrives minutes later.
- With the default safeguards, a round is skipped when the traffic has not drifted, and then nothing is proved.
- With `--verify`, each device also keeps its own signed note of every update it sends and its own copy of its proofs (`published/`). The re-check reports an update the ledger does not have, and a proof the record says never arrived although the device's copy checks out. A copy cannot show when it was written.
- Not in these two: the on-chain receipts, which are what show when a device had its proofs. Devices here are threads or processes on one computer.

On the live page (`python -m live.app`, lab packets mode), "Zero-knowledge proofs" can be set to "record only" or "required to count"; it turns federated rounds on and signs and re-checks them. Choose "on, rounds forced" under Safeguards, or no round runs. While a round is proving, the page says so; each round then lists what every device's proof showed, and the re-check at the end says how many proofs it verified again. The recorded scenarios are shorter than a round of proofs, so the page waits for the last round after the traffic ends (Stop waits too). Checked in the browser, `align` mode: a 5-device round took about 100 s with 25 proofs; with one device scaling its update tenfold, that device showed as proved but outside the size rule and was rejected by the gate.

The page's "prover" choice can use the faster native prover (Docker Desktop must be running; the page says so if it is not). The same 5-device round took 50 s with it against about 100 s with the standard one (one run of the faster, two of the standard, plugged in).

## The setup

Groth16 needs two setup steps. Whoever knows the secrets of a step could make proofs of false statements.

1. **Shared step (powers of tau): now from a public ceremony.** All three keys were rebuilt from `powersOfTau28_hez_final_20.ptau`
   (1,208,042,648 bytes, from `circom.info`, the address in the snarkjs README, which describes the files as having 54 contributions and a
   beacon). The downloaded file's blake2b hash equals the one published there. It is safe if any one contributor discarded their secret.
2. **Per-circuit step: now two contributors.** Each of the three keys has the contribution made on this laptop and a second one made by a
   teammate on their own computer. Forging a proof would need **both** secrets. `snarkjs zkey verify` accepted each returned key against its
   circuit and the public file, showed the first contribution unchanged and exactly one added, and the added contribution's hash equalled the
   one the teammate sent separately. This is trust in two people who know each other, not in an open ceremony; nothing can show that either
   secret was destroyed. The contributor entered the author's name as the label stored in the key files.
   `python zk/scripts/contribution.py package` makes the folder to send to a contributor (they run `node contribute.js`); `check` and
   `install` verify what comes back and put the new keys in place.

Build with `zk/scripts/build.ps1 -Ptau <file>`. The circuits are unchanged. The run times, gas and F1 figures in this document are from runs
with the keys built from the public file, before the second contribution (the circuits and key sizes are the same); where a figure was not
re-measured, the text says it is from the earlier test setup.

**Runs made before the change** can still be checked. The verification keys of every set are in `zk/keys/` (`test`, `public`, and `shared`, the current one), each new run records which key it
used, and `python -m distributed.run --recheck --run-dir <dir> --allow-test-keys` checks a run made with the old test keys. Those are accepted
only when the auditor asks for it, because their setup was made on one laptop. A run that used a chain also needs that chain to still be
there.

## Optional enforcement (`--zk-enforce`)

By default the proofs are evidence only. `--zk-enforce proof` leaves out of the aggregation any update **without a valid proof**; `--zk-enforce
rules` also leaves out, in `align` mode, an update whose proved numbers break the size or the direction rule. It needs `--zk`, defaults to `off`
(nothing changes), and is decided from the device's record alone (`zk.admits`): for the size layouts a proof exists only within the bound,
for `align` the record carries the two verdicts.

- The record keeps the gate's score and verdict, so **reputation is unchanged**: the enforcement affects only what is aggregated. The record's
  `included` is false and its `reason` says "left out by the zero-knowledge enforcement", and both are hashed onto the ledger.
- The outsider audit derives the same set of left-out updates from the records (whose numbers it recomputes from the stored updates),
  rebuilds the aggregation with them removed, and compares the result with the anchored model. An audit that is not told about the
  enforcement does not get the recorded model; a record that says an unadmitted update was aggregated is flagged.
- **Real run** (`--zk-mode align --zk-enforce rules --zk-receipts`, demo data, devices 1, 4 and 7 flipping labels, 3 rounds, chain and IPFS, 1,067 s): the five
  device-rounds that broke a rule (three on direction in round 2, two on size in round 3) were left out, the audit rebuilt the aggregation
  with them removed and the model matched, and the macro F1 was 0.626, the same as the run without enforcement, because here the gate had
  already refused the same updates.

### The server's "no proof arrived" can be checked

Each device signs the proofs it hands in (including "could not prove") and publishes its own copy under `published/proofs/`. The server
refuses a submission the device did not sign, and records the hash and signature of what it received. The audit takes the devices' copies
(from the devices, as it does their addresses) and, for every update recorded without a valid proof, checks the copy's signature and its
proofs against the update on the ledger. If they check out, the audit fails and names the device. A test makes the server claim that one
device sent nothing: the audit flags that device, does not flag a device whose proof was forged, and ignores a copy with another's signature.

**When the device had them (`--zk-receipts`, needs `--chain`).** Before handing in its proofs, each device itself posts their signed hash
to a contract (`ProofReceipts.sol`), which accepts only the signature of the key registered for that device and never replaces a receipt.
The audit compares block numbers: a receipt earlier than the ledger's record of that device and round means the server dropped the proof;
a later or missing one is listed as late and not held against the server. The audit checks that the address holds this contract's code.

**Putting a dropped device back.** For each round where an admissible update was dropped, the audit redoes the aggregation with it
included, from the recorded starting model, and writes the corrected model to `<run_dir>/corrected/`. Later rounds cannot be redone this
way, because the devices trained from the model the server sent; the corrected model is not anchored or fed back into the run.

A test on a local chain has the server lie about one device while another posts its receipt late: only the first is flagged and put back,
and the corrected model equals the aggregation with it included. **Real run** (demo data, label flipping by devices 1, 4 and 7, 3 rounds,
chain, IPFS, on-chain proof checks, receipts, `align`, `rules`; 1,067 s): all 27 receipts came before their records, the audit was valid,
nothing was dropped or late, the same five device-rounds were left out and the macro F1 was 0.626, as without receipts.

**What remains:** without `--zk-receipts` the copy carries no time. A device whose copy never reaches the auditor has no case. The posts
come from the local chain's funded accounts; on a public chain each device would need to pay for its own, and a server that controls the
chain itself could delay a post.

### Without a gate, the proofs decide alone

Where the server runs the gate, the proof's verdicts equal the gate's, so `rules` leaves out nothing more. The server can now also run
without one (`--defence fedavg`, `median`, `trimmed`, `multikrum`). **Real run** (demo data, devices 1, 4 and 7 flipping signs, 3 rounds,
in-memory ledger, `--zk-mode align`): macro F1 **0.010** with the proofs as evidence only (1,078 s) and **0.649** with `--zk-enforce rules`
(1,012 s). The enforced run left out the nine attacker device-rounds and none of the 18 honest ones. This shows that the proof rules can
stand in for the gate with a checkable verdict; it is not a stronger rule than the gate, and what passes the gate passes it.