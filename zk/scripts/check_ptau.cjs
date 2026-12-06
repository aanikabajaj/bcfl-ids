// Exit 0 if a powers-of-tau file is complete (the Lagrange sections 12-15 that "prepare phase2" writes last are all there), else 1.
//   node zk/scripts/check_ptau.cjs zk/build/pot20_final.ptau
// An interrupted "prepare phase2" leaves a file of the full size whose last sections are missing; snarkjs then hangs instead of failing.
const path = require("path");
const bfu = require(path.join(__dirname, "..", "node_modules", "@iden3", "binfileutils"));
(async () => {
    try {
        const { sections } = await bfu.readBinFile(process.argv[2], "ptau", 1, 1 << 22, 1 << 24);
        const missing = [1, 2, 3, 4, 5, 6, 7, 12, 13, 14, 15].filter((s) => !sections[s]);
        console.log(missing.length ? `incomplete: sections ${missing.join(",")} missing` : "complete");
        process.exit(missing.length ? 1 : 0);
    } catch (e) {
        console.log("unreadable: " + e.message);
        process.exit(1);
    }
})();
