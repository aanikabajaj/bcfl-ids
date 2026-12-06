"""A valid proof for the contract tests, made from the current proving key. Run again if the key is rebuilt (then the verifier
must be exported again too):
    python zk/scripts/make_fixture.py            # chunk layout:  snarkjs zkey export solidityverifier zk/build/n4000/key.zkey blockchain/contracts/NormVerifier.sol
    python zk/scripts/make_fixture.py align      # aligned layout: snarkjs zkey export solidityverifier zk/build/align4000/key.zkey blockchain/contracts/AlignVerifier.sol (rename to AlignNormVerifier)
    python zk/scripts/make_fixture.py single     # single layout: snarkjs zkey export solidityverifier zk/build/n23819/key.zkey blockchain/contracts/SingleNormVerifier.sol
                                                 #                (then rename its contract to SingleNormVerifier)
"""
import json
import sys

import numpy as np

from bcfl_ids import zk

if sys.argv[1:] == ["align"]:   # one chunk of an update that points along the reference, and the same update reversed
    rng = np.random.default_rng(7)
    updates = rng.normal(0, 0.003, (5, 4000))
    updates[:, :200] += 0.004
    step = zk.choose_step(updates)
    ref = zk.quantise(zk.reference(updates), step, zk.ALIGN)

    def entry(update):
        chunks = zk.quantise(update, step, zk.ALIGN)
        proof = zk.prove_align(chunks, ref)[0]
        assert proof["ok"] and zk.verify([proof], zk.ALIGN) == [True]
        a, b, c, pub = zk.calldata(proof)
        return {"a": [str(x) for x in a], "b": [[str(x) for x in r] for r in b], "c": [str(x) for x in c], "pub": [str(x) for x in pub], "numbers": zk.decode_align(proof["publicSignals"])}

    good, reversed_ = entry(updates[0]), entry(-updates[0])
    bound = zk.align_bound(updates, step, 4.0)
    json.dump({"good": good, "reversed": reversed_, "bound2": str(bound), "chunkOffset": str(zk.chunk_offset())}, open("blockchain/test/fixtures/align_proof.json", "w"), indent=1)
    print("align_proof.json written; bound", bound, "good dot", good["numbers"]["dot"], "reversed dot", reversed_["numbers"]["dot"])
    raise SystemExit
layout = zk.SINGLE if sys.argv[1:] == ["single"] else zk.CHUNKED
rng = np.random.default_rng(7)
update = rng.normal(0, 0.003, layout.size or 4000)
step = zk.choose_step(update[None, :])
chunks = zk.quantise(update, step, layout)
bound = zk.energies(update, step, layout)[0] * 2
proof = zk.prove(chunks, [bound], layout)[0]
assert proof["ok"] and zk.verify([proof], layout) == [True]
a, b, c, pub = zk.calldata(proof)
name = "norm_proof_single.json" if layout is zk.SINGLE else "norm_proof.json"
json.dump({"a": [str(x) for x in a], "b": [[str(x) for x in r] for r in b], "c": [str(x) for x in c], "pub": [str(x) for x in pub]}, open(f"blockchain/test/fixtures/{name}", "w"), indent=1)
print(f"{name} written; commitment", pub[0], "bound", pub[1])
