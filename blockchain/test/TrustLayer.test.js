const { expect } = require("chai");
const { ethers } = require("hardhat");

const H1 = ethers.id("update");
const H2 = ethers.id("record");

describe("TrustLayer", function () {
  let contract, oracle, client;

  beforeEach(async function () {
    [oracle, client] = await ethers.getSigners();
    contract = await (await ethers.getContractFactory("TrustLayer")).deploy();
    await contract.registerClient(1);
  });

  it("starts a registered client at 70", async function () {
    expect(await contract.reputation(1)).to.equal(70);
    expect(await contract.clientCount()).to.equal(1);
  });

  it("refuses a second registration, so a record cannot be wiped", async function () {
    await expect(contract.registerClient(1)).to.be.revertedWithCustomError(contract, "AlreadyRegistered");
  });

  it("only lets the oracle register clients", async function () {
    await expect(contract.connect(client).registerClient(2)).to.be.revertedWithCustomError(contract, "NotOracle");
  });

  it("stops a client from submitting its own score", async function () {
    await expect(contract.connect(client).submitScore(1, 1, 100, H1, H2)).to.be.revertedWithCustomError(contract, "NotOracle");
  });

  it("stops a client from anchoring a model", async function () {
    await expect(contract.connect(client).anchorModel(1, H1)).to.be.revertedWithCustomError(contract, "NotOracle");
  });

  it("refuses scores above 100", async function () {
    await expect(contract.submitScore(1, 1, 101, H1, H2)).to.be.revertedWithCustomError(contract, "ScoreOutOfRange");
  });

  it("refuses scores for unregistered clients", async function () {
    await expect(contract.submitScore(1, 9, 80, H1, H2)).to.be.revertedWithCustomError(contract, "NotRegistered");
  });

  it("adds 2 on an accepted score and treats 50 as the pass mark", async function () {
    await contract.submitScore(1, 1, 50, H1, H2);
    expect(await contract.reputation(1)).to.equal(72);
    expect((await contract.entryAt(0)).accepted).to.equal(true);
  });

  it("removes 10 on a rejected score and treats 49 as a fail", async function () {
    await contract.submitScore(1, 1, 49, H1, H2);
    expect(await contract.reputation(1)).to.equal(60);
    expect((await contract.entryAt(0)).accepted).to.equal(false);
  });

  it("never goes above 100", async function () {
    for (let i = 0; i < 20; i++) await contract.submitScore(i, 1, 100, H1, H2);
    expect(await contract.reputation(1)).to.equal(100);
  });

  it("never reaches 0, which would mean not registered", async function () {
    for (let i = 0; i < 12; i++) await contract.submitScore(i, 1, 0, H1, H2);
    expect(await contract.reputation(1)).to.equal(1);
    await expect(contract.submitScore(13, 1, 80, H1, H2)).to.not.be.reverted;
  });

  it("puts a client on probation below 50, then lets it recover", async function () {
    for (let i = 0; i < 3; i++) await contract.submitScore(i, 1, 0, H1, H2);
    expect(await contract.reputation(1)).to.equal(40);
    expect(await contract.onProbation(1)).to.equal(true);
    for (let i = 3; i < 8; i++) await contract.submitScore(i, 1, 90, H1, H2);
    expect(await contract.reputation(1)).to.equal(50);
    expect(await contract.onProbation(1)).to.equal(false);
  });

  it("stores the full entry with its hashes", async function () {
    await contract.submitScore(7, 1, 88, H1, H2);
    const e = await contract.entryAt(0);
    expect(e.round).to.equal(7);
    expect(e.client).to.equal(1);
    expect(e.score).to.equal(88);
    expect(e.repBefore).to.equal(70);
    expect(e.repAfter).to.equal(72);
    expect(e.updateHash).to.equal(H1);
    expect(e.recordHash).to.equal(H2);
  });

  it("returns the whole ledger in one call", async function () {
    await contract.submitScore(1, 1, 90, H1, H2);
    await contract.submitScore(2, 1, 10, H1, H2);
    const all = await contract.allEntries();
    expect(all.length).to.equal(2);
    expect(all[1].score).to.equal(10);
    expect(all[1].repAfter).to.equal(62);
  });

  it("refuses a second verdict for the same round and client", async function () {
    await contract.submitScore(1, 1, 10, H1, H2);
    await expect(contract.submitScore(1, 1, 90, H1, H2)).to.be.revertedWithCustomError(contract, "AlreadyRecorded");
    expect(await contract.reputation(1)).to.equal(60);
    expect(await contract.entryCount()).to.equal(1);
    await expect(contract.submitScore(2, 1, 90, H1, H2)).to.not.be.reverted;
  });

  it("refuses a repeat in the batched contract, across and within batches", async function () {
    const batch = await (await ethers.getContractFactory("TrustLayerBatch")).deploy();
    await batch.registerClients([1, 2]);
    await expect(batch.commitRound(1, H1, [1, 1], [1, 1], [90, 90], [H1, H1], [H2, H2])).to.be.revertedWithCustomError(batch, "AlreadyRecorded");
    await batch.commitRound(1, H1, [1], [1], [90], [H1], [H2]);
    await expect(batch.commitRound(2, H1, [1], [1], [10], [H1], [H2])).to.be.revertedWithCustomError(batch, "AlreadyRecorded");
    await expect(batch.commitRound(2, H1, [1], [2], [90], [H1], [H2])).to.not.be.reverted;
    expect(await batch.reputation(1)).to.equal(72);
  });

  it("anchors the feature scale once, from registered clients only", async function () {
    await expect(contract.connect(client).anchorScale([1], [H1], H2)).to.be.revertedWithCustomError(contract, "NotOracle");
    await expect(contract.anchorScale([9], [H1], H2)).to.be.revertedWithCustomError(contract, "NotRegistered");
    await expect(contract.anchorScale([1, 1], [H1, H1], H2)).to.be.revertedWithCustomError(contract, "BadScale");
    await contract.anchorScale([1], [H1], H2);
    const [hash, ids, hashes] = await contract.scaleRecord();
    expect(hash).to.equal(H2);
    expect(ids.map(Number)).to.deep.equal([1]);
    expect(hashes[0]).to.equal(H1);
    await expect(contract.anchorScale([1], [H1], H1)).to.be.revertedWithCustomError(contract, "ScaleAlreadyAnchored");
  });

  it("takes a signing device's hash only with its signature", async function () {
    const device = ethers.Wallet.createRandom();
    await contract.registerDevice(2, device.address);
    const sign = async (who, kind, round, id, hash) =>
      who.signMessage(ethers.getBytes(ethers.solidityPackedKeccak256(["address", "uint8", "uint32", "uint32", "bytes32"], [await contract.getAddress(), kind, round, id, hash])));
    const good = await sign(device, 1, 4, 2, H1);
    await expect(contract.submitScore(4, 2, 90, H1, H2)).to.be.revertedWithCustomError(contract, "SignatureRequired");
    await expect(contract.submitSigned(4, 2, 90, H2, H2, good)).to.be.revertedWithCustomError(contract, "BadSignature");
    await expect(contract.submitSigned(5, 2, 90, H1, H2, good)).to.be.revertedWithCustomError(contract, "BadSignature");
    await expect(contract.submitSigned(4, 2, 90, H1, H2, await sign(ethers.Wallet.createRandom(), 1, 4, 2, H1))).to.be.revertedWithCustomError(contract, "BadSignature");
    await contract.submitSigned(4, 2, 90, H1, H2, good);
    expect(await contract.reputation(2)).to.equal(72);
    await expect(contract.anchorScale([2], [H1], H2)).to.be.revertedWithCustomError(contract, "SignatureRequired");
    await expect(contract.anchorSignedScale([2], [H1], H2, [good])).to.be.revertedWithCustomError(contract, "BadSignature");
    await contract.anchorSignedScale([2], [H1], H2, [await sign(device, 2, 0, 2, H1)]);
    expect(await contract.scaleHash()).to.equal(H2);
  });

  it("anchors the bin edges once, from registered clients only, signed where the device signs", async function () {
    await expect(contract.connect(client).anchorEdges([1], [H1], H2)).to.be.revertedWithCustomError(contract, "NotOracle");
    await expect(contract.anchorEdges([9], [H1], H2)).to.be.revertedWithCustomError(contract, "NotRegistered");
    await expect(contract.anchorEdges([1, 1], [H1, H1], H2)).to.be.revertedWithCustomError(contract, "BadEdges");
    const device = ethers.Wallet.createRandom();
    await contract.registerDevice(2, device.address);
    await expect(contract.anchorEdges([2], [H1], H2)).to.be.revertedWithCustomError(contract, "SignatureRequired");
    const digest = ethers.solidityPackedKeccak256(["address", "uint8", "uint32", "uint32", "bytes32"], [await contract.getAddress(), 3, 0, 2, H1]);
    const good = await device.signMessage(ethers.getBytes(digest));
    await expect(contract.anchorSignedEdges([2], [H2], H2, [good])).to.be.revertedWithCustomError(contract, "BadSignature");
    await contract.anchorSignedEdges([2], [H1], H2, [good]);
    const [hash, ids, hashes] = await contract.edgesRecord();
    expect(hash).to.equal(H2);
    expect(ids.map(Number)).to.deep.equal([2]);
    expect(hashes[0]).to.equal(H1);
    await expect(contract.anchorEdges([1], [H1], H1)).to.be.revertedWithCustomError(contract, "EdgesAlreadyAnchored");
  });

  it("takes a signing device's update in the batched contract only with its signature", async function () {
    const batch = await (await ethers.getContractFactory("TrustLayerBatch")).deploy();
    const device = ethers.Wallet.createRandom();
    await batch.registerDevices([7], [device.address]);
    const sign = async (who, round, id, hash) =>
      who.signMessage(ethers.getBytes(ethers.solidityPackedKeccak256(["address", "uint8", "uint32", "uint32", "bytes32"], [await batch.getAddress(), 1, round, id, hash])));
    await expect(batch.commitRound(1, H2, [1], [7], [90], [H1], [H2])).to.be.revertedWithCustomError(batch, "SignatureRequired");
    const row = (signature, hash = H1) => ({ round: 1, client: 7, score: 90, updateHash: hash, recordHash: H2, signature });
    const good = await sign(device, 1, 7, H1);
    await expect(batch.commitSignedRound(1, H2, [row(good, H2)])).to.be.revertedWithCustomError(batch, "BadSignature");
    await expect(batch.commitSignedRound(1, H2, [row(await sign(ethers.Wallet.createRandom(), 1, 7, H1))])).to.be.revertedWithCustomError(batch, "BadSignature");
    await batch.commitSignedRound(1, H2, [row(good)]);
    expect(await batch.reputation(7)).to.equal(72);
    expect(await batch.modelHash(1)).to.equal(H2);
  });

  it("emits ScoreRecorded", async function () {
    await expect(contract.submitScore(1, 1, 90, H1, H2)).to.emit(contract, "ScoreRecorded").withArgs(1, 1, 90, true, 72, H1, H2);
  });

  it("anchors a model hash once only", async function () {
    await contract.anchorModel(3, H1);
    expect(await contract.modelHash(3)).to.equal(H1);
    expect(await contract.latestRound()).to.equal(3);
    await expect(contract.anchorModel(3, H2)).to.be.revertedWithCustomError(contract, "RoundAlreadyAnchored");
  });

  it("exposes the same constants the Python ledger uses", async function () {
    expect(await contract.REP_START()).to.equal(70);
    expect(await contract.REP_GAIN()).to.equal(2);
    expect(await contract.REP_LOSS()).to.equal(10);
    expect(await contract.REP_FLOOR()).to.equal(1);
    expect(await contract.REP_PROBATION()).to.equal(50);
    expect(await contract.SCORE_PASS()).to.equal(50);
  });
});
