"""A valid proof for the contract tests, made from the current proving key. Run again if the key is rebuilt (then the verifier
must be exported again too):
    python zk/scripts/make_fixture.py            # chunk layout:  snarkjs zkey export solidityverifier zk/build/n4000/key.zkey blockchain/contracts/NormVerifier.sol
    python zk/scripts/make_fixture.py single     # single layout: snarkjs zkey export solidityverifier zk/build/n23819/key.zkey blockchain/contracts/SingleNormVerifier.sol
                                                 #                (then rename its contract to SingleNormVerifier)
"""
import json
import sys

import numpy as np

from bcfl_ids import zk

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
