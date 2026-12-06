"""A valid proof for the contract tests, made from the current proving key. Run again if the key is rebuilt (then NormVerifier.sol
must be exported again too: `snarkjs zkey export solidityverifier zk/build/n4000/key.zkey blockchain/contracts/NormVerifier.sol`)."""
import json

import numpy as np

from bcfl_ids import zk

rng = np.random.default_rng(7)
update = rng.normal(0, 0.003, 4000)
step = zk.choose_step(update[None, :])
chunks = zk.quantise(update, step)
bound = zk.energies(update, step)[0] * 2
proof = zk.prove(chunks, [bound])[0]
assert proof["ok"] and zk.verify([proof]) == [True]
a, b, c, pub = zk.calldata(proof)
json.dump({"a": [str(x) for x in a], "b": [[str(x) for x in r] for r in b], "c": [str(x) for x in c], "pub": [str(x) for x in pub]}, open("blockchain/test/fixtures/norm_proof.json", "w"), indent=1)
print("fixture written; commitment", pub[0], "bound", pub[1])