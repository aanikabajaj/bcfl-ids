const { expect } = require("chai");
const { ethers } = require("hardhat");
const fx = require("./fixtures/align_proof.json");

// The proofs in the fixture belong to the verification key inside contracts/AlignVerifier.sol (see zk/scripts/make_fixture.py align).
// "good" is a chunk of an update that points along the reference, "reversed" is the same update negated. Both are valid proofs.
describe("AlignProofRegistry", function () {
  let registry, other;
  const refCommitment = fx.good.pub[1];
  const send = (round, client, p = fx.good, signer = registry) => signer.recordProofs(round, client, [p.a], [p.b], [p.c], [p.pub]);

  beforeEach(async function () {
    [, other] = await ethers.getSigners();
    const verifier = await (await ethers.getContractFactory("AlignNormVerifier")).deploy();
    registry = await (await ethers.getContractFactory("AlignProofRegistry")).deploy(await verifier.getAddress(), BigInt(fx.chunkOffset));
    await registry.setReference(1, [refCommitment], BigInt(fx.bound2), 1, 10);
  });

  it("verifies a proof and decides both rules from its numbers", async function () {
    await send(1, 4);
    const r = await registry.resultOf(1, 4);
    expect(r.energy.toString()).to.equal(String(fx.good.numbers.energy));
    expect(r.refEnergy.toString()).to.equal(String(fx.good.numbers.ref_energy));
    expect(r.dot.toString()).to.equal(String(fx.good.numbers.dot));
    expect(r.commitments[0].toString()).to.equal(fx.good.pub[0]);
    expect(r.sizeOk).to.equal(true);
    expect(r.directionOk).to.equal(true);
  });

  it("records a valid proof of a reversed update, and marks its direction as failing", async function () {
    await send(1, 5, fx.reversed);
    const r = await registry.resultOf(1, 5);
    expect(r.dot < 0n).to.equal(true);
    expect(r.sizeOk).to.equal(true);
    expect(r.directionOk).to.equal(false);
  });

  it("marks a size that is over the bound", async function () {
    await registry.setReference(2, [refCommitment], BigInt(fx.good.numbers.energy) - 1n, 1, 10);
    await send(2, 4);
    const r = await registry.resultOf(2, 4);
    expect(r.sizeOk).to.equal(false);
    expect(r.directionOk).to.equal(true);
  });

  it("refuses a proof that does not verify, or one made against another reference", async function () {
    const forged = { ...fx.good, pub: [fx.good.pub[0], fx.good.pub[1], (BigInt(fx.good.pub[2]) / 3n).toString(), fx.good.pub[3], fx.good.pub[4]] };
    await expect(send(1, 4, forged)).to.be.revertedWithCustomError(registry, "BadProof");
    await registry.setReference(3, ["12345"], BigInt(fx.bound2), 1, 10);
    await expect(send(3, 4)).to.be.revertedWithCustomError(registry, "WrongReference");
    expect((await registry.resultOf(1, 4)).recorded).to.equal(false);
  });

  it("needs a reference first, takes one per round, and records a device once, for the oracle only", async function () {
    await expect(send(9, 4)).to.be.revertedWithCustomError(registry, "NoReference");
    await expect(registry.setReference(1, [refCommitment], 1, 1, 10)).to.be.revertedWithCustomError(registry, "AlreadySet");
    await send(1, 4);
    await expect(send(1, 4)).to.be.revertedWithCustomError(registry, "AlreadyRecorded");
    await expect(send(1, 6, fx.good, registry.connect(other))).to.be.revertedWithCustomError(registry, "NotOracle");
    await expect(registry.connect(other).setReference(5, [refCommitment], 1, 1, 10)).to.be.revertedWithCustomError(registry, "NotOracle");
  });

  it("refuses a call with another number of chunks than the reference", async function () {
    await expect(registry.recordProofs(1, 4, [fx.good.a, fx.good.a], [fx.good.b, fx.good.b], [fx.good.c, fx.good.c], [fx.good.pub, fx.good.pub])).to.be.revertedWithCustomError(registry, "LengthMismatch");
  });

  it("costs about what one Groth16 check costs", async function () {
    const receipt = await (await send(1, 4)).wait();
    console.log("      gas for one aligned chunk proof:", receipt.gasUsed.toString());
    expect(receipt.gasUsed).to.be.lessThan(500000n);
  });
});
