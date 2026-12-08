// Adds your own secret to three proof keys. Run:  node contribute.js
// The secret is made inside this program from your typing and your computer's random numbers, and is never written anywhere.
const path = require("path");
const fs = require("fs");
const crypto = require("crypto");
const readline = require("readline");
const snarkjs = require("snarkjs");

const FILES = ["chunks", "single", "align"];

function reader() {
    const lines = readline.createInterface({ input: process.stdin })[Symbol.asyncIterator]();
    return async (question) => {
        process.stdout.write(question);
        const next = await lines.next();
        return next.done ? "" : next.value;
    };
}

async function main() {
    const here = __dirname;
    const missing = FILES.filter((f) => !fs.existsSync(path.join(here, `${f}.zkey`)));
    if (missing.length) throw new Error(`missing next to this script: ${missing.map((f) => f + ".zkey").join(", ")}`);
    const ask = reader();
    const name = (await ask("Your name (it is written into the key files): ")).trim();
    if (!name) throw new Error("a name is needed");
    const typed = await ask("Type a long line of random characters, then press Enter: ");
    if (typed.length < 20) throw new Error("please type at least 20 characters");
    const out = path.join(here, "send_back");
    fs.mkdirSync(out, { recursive: true });
    const hashes = [];
    for (const f of FILES) {
        console.log(`\nWorking on ${f}.zkey (the largest can take a few minutes)...`);
        const entropy = typed + crypto.randomBytes(64).toString("hex");
        const hash = await snarkjs.zKey.contribute(path.join(here, `${f}.zkey`), path.join(out, `${f}.zkey`), name, entropy);
        if (!hash) throw new Error(`${f}.zkey could not be processed`);
        hashes.push(`${f} ${Buffer.from(hash).toString("hex")}`);
    }
    console.log("\nDone. Send back the three files in the folder send_back.");
    console.log("Send these three lines SEPARATELY (for example as a chat message):\n");
    console.log(hashes.join("\n"));
    process.exit(0);
}

main().catch((e) => {
    console.error("Stopped:", e.message);
    process.exit(1);
});
