// Prove, commit, verify or export calldata for a list of items, so one start of node serves many chunks.
//   node zk/scripts/zk_tool.cjs <job.json>
// The job file is {"cmd": "prove|commit|verify|calldata", ...}; the answer is written to job.out as JSON.
const fs = require("fs");
const path = require("path");
const snarkjs = require("snarkjs");

async function one(job, item) {
  if (job.cmd === "prove") {
    const input = item.inputs || { q: item.q, bound2: item.bound2 };   // inputs: any other circuit, e.g. norm_align (q and m)
    const { proof, publicSignals } = await snarkjs.groth16.fullProve(input, job.wasm, job.zkey);
    return { ok: true, proof, publicSignals };
  }
  if (job.cmd === "commit") {
    const wtns = path.join(path.dirname(job.out), `commit_${process.pid}.wtns`);
    await snarkjs.wtns.calculate({ q: item.q }, job.wasm, wtns);
    const witness = await snarkjs.wtns.exportJson(wtns);
    fs.rmSync(wtns, { force: true });
    return { ok: true, commitment: witness[1].toString() };   // witness[0] is the constant 1, then the output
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
