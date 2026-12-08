// Prove, commit, verify or export calldata for a list of items, so one start of node serves many chunks.
//   node zk/scripts/zk_tool.cjs <job.json>
// The job file is {"cmd": "prove|commit|verify|calldata", ...}; the answer is written to job.out as JSON.
const fs = require("fs");
const snarkjs = require("snarkjs");

// One value of a .wtns witness, read from its bytes (turning the whole witness into JSON takes longer than computing it).
// Layout: "wtns", version, number of sections; each section is id (4 bytes), length (8), data; section 2 holds 32-byte values.
function entry(data, index) {
  const bytes = Buffer.from(data.buffer, data.byteOffset, data.byteLength);
  if (bytes.toString("latin1", 0, 4) !== "wtns") throw new Error("not a witness file");
  for (let at = 12; at < bytes.length;) {
    const id = bytes.readUInt32LE(at), size = Number(bytes.readBigUInt64LE(at + 4));
    at += 12;
    if (id === 2) return BigInt("0x" + Buffer.from(bytes.subarray(at + 32 * index, at + 32 * (index + 1))).reverse().toString("hex"));
    at += size;
  }
  throw new Error("the witness has no values");
}

async function one(job, item) {
  if (job.cmd === "prove") {
    const input = item.inputs || { q: item.q, bound2: item.bound2 };   // inputs: any other circuit, e.g. norm_align (q and m)
    const { proof, publicSignals } = await snarkjs.groth16.fullProve(input, job.wasm, job.zkey);
    return { ok: true, proof, publicSignals };
  }
  if (job.cmd === "witness") {   // for a prover outside Node: only the witness, written where the item says
    const wtns = { type: "mem" };   // in memory first: a refused witness would otherwise leave a file open and crash Node later
    await snarkjs.wtns.calculate(item.inputs || { q: item.q, bound2: item.bound2 }, job.wasm, wtns);
    fs.writeFileSync(item.wtns, wtns.data);
    return { ok: true };
  }
  if (job.cmd === "commit") {
    const wtns = { type: "mem" };
    await snarkjs.wtns.calculate({ q: item.q }, job.wasm, wtns);
    return { ok: true, commitment: entry(wtns.data, 1).toString() };   // entry 0 is the constant 1, then the output
  }
  if (job.cmd === "verify") {
    const vkey = JSON.parse(fs.readFileSync(job.vkey, "utf8"));
    return { ok: await snarkjs.groth16.verify(vkey, item.publicSignals, item.proof) };
  }
  if (job.cmd === "calldata") {
    return { ok: true, calldata: await snarkjs.groth16.exportSolidityCallData(item.proof, item.publicSignals) };
  }
  throw new Error(`unknown command ${job.cmd}`);
}

(async () => {
  const job = JSON.parse(fs.readFileSync(process.argv[2], "utf8"));
  const results = [];
  for (const item of job.items) {
    try {
      results.push(await one(job, item));
    } catch (error) {   // a witness that breaks the circuit's rules, for example, is an answer, not a crash
      results.push({ ok: false, error: String(error.message || error).split("\n")[0] });
    }
  }
  fs.writeFileSync(job.out, JSON.stringify(results));
  process.exit(0);
})();
