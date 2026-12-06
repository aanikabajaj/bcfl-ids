const { expect } = require("chai");
const { ethers } = require("hardhat");
const proof = require("./fixtures/norm_proof.json");

// The proof in the fixture belongs to the verification key inside contracts/NormVerifier.sol (see zk/scripts/make_fixture.py).
describe("NormProofRegistry", function () {
  let registry, other;

  beforeEach(async function () {
    [, other] = await ethers.getSigners();
    const verifier = await (await ethers.getContractFactory("Groth16Verifier")).deploy();
    registry = await (await ethers.getContractFactory("NormProofRegistry")).deploy(await verifier.getAddress());
  });

  const send = (round, client, pub = proof.pub, signer = registry) => signer.recordProofs(round, client, [proof.a], [proof.b], [proof.c], [pub]);

  it("verifies a proof on chain and keeps its commitment and bound", async function () {
    await send(1, 4);
    expect(await registry.chunkCount(1, 4)).to.equal(1);
    const [commitment, bound2] = await registry.chunkAt(1, 4, 0);
    expect(commitment.toString()).to.equal(proof.pub[0]);
    expect(bound2.toString()).to.equal(proof.pub[1]);
  });

  it("refuses a proof for another bound or another commitment", async function () {
    await expect(send(1, 4, [proof.pub[0], (BigInt(proof.pub[1]) * 3n).toString()])).to.be.revertedWithCustomError(registry, "BadProof");
    await expect(send(1, 4, ["12345", proof.pub[1]])).to.be.revertedWithCustomError(registry, "BadProof");
    expect(await registry.chunkCount(1, 4)).to.equal(0);
  });

  it("records a device's proofs for a round only once, and only for the oracle", async function () {
    await send(1, 4);
    await expect(send(1, 4)).to.be.revertedWithCustomError(registry, "AlreadyRecorded");
    await send(2, 4);
    await expect(send(3, 4, proof.pub, registry.connect(other))).to.be.revertedWithCustomError(registry, "NotOracle");
  });

  it("refuses a call whose lists do not line up, or an empty one", async function () {
    await expect(registry.recordProofs(1, 4, [proof.a, proof.a], [proof.b], [proof.c], [proof.pub])).to.be.revertedWithCustomError(registry, "LengthMismatch");
    await expect(registry.recordProofs(1, 4, [], [], [], [])).to.be.revertedWithCustomError(registry, "LengthMismatch");
  });

  it("costs about what one Groth16 check costs", async function () {
    const receipt = await (await send(1, 4)).wait();
    console.log("      gas for one chunk proof:", receipt.gasUsed.toString());
    expect(receipt.gasUsed).to.be.lessThan(400000n);
  });
});