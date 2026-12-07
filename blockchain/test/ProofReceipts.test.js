const { expect } = require("chai");
const { ethers } = require("hardhat");

describe("ProofReceipts", function () {
  const submission = "0x" + "ab".repeat(32);

  async function setup() {
    const ledger = await (await ethers.getContractFactory("TrustLayer")).deploy();
    const receipts = await (await ethers.getContractFactory("ProofReceipts")).deploy();
    const device = ethers.Wallet.createRandom();
    await ledger.registerDevice(3, device.address);
    const sign = (wallet, round, hash) =>
      wallet.signMessage(ethers.getBytes(ethers.solidityPackedKeccak256(["address", "uint8", "uint32", "uint32", "bytes32"], [ledger.target, 4, round, 3, hash])));
    return { ledger, receipts, device, sign };
  }

  it("keeps the hash and block of a post signed by the registered device, whoever sends it", async function () {
    const { ledger, receipts, device, sign } = await setup();
    const [, other] = await ethers.getSigners();
    const tx = await (await receipts.connect(other).post(ledger.target, 1, 3, submission, await sign(device, 1, submission))).wait();
    const held = await receipts.receipts(ledger.target, 1, 3);
    expect(held.submission).to.equal(submission);
    expect(held.blockNumber).to.equal(tx.blockNumber);
  });

  it("refuses another key's signature, a signature for another round, and a second post", async function () {
    const { ledger, receipts, device, sign } = await setup();
    await expect(receipts.post(ledger.target, 1, 3, submission, await sign(ethers.Wallet.createRandom(), 1, submission))).to.be.revertedWithCustomError(receipts, "BadSignature");
    await expect(receipts.post(ledger.target, 2, 3, submission, await sign(device, 1, submission))).to.be.revertedWithCustomError(receipts, "BadSignature");
    await receipts.post(ledger.target, 1, 3, submission, await sign(device, 1, submission));
    await expect(receipts.post(ledger.target, 1, 3, submission, await sign(device, 1, submission))).to.be.revertedWithCustomError(receipts, "AlreadyPosted");
  });
});
