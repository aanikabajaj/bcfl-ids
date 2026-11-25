// A local chain that mines one block per second instead of instantly, to measure commit latency as it would be on a
// real chain with a block time. Used only by experiments_ae/chain_latency.py:  npx hardhat node --config hardhat.interval.config.js --port 8592
require("@nomicfoundation/hardhat-ethers");
require("@nomicfoundation/hardhat-chai-matchers");

module.exports = {
  solidity: { version: "0.8.24", settings: { optimizer: { enabled: true, runs: 200 } } },
  networks: {
    hardhat: { chainId: 31337, mining: { auto: false, interval: 1000 } },
  },
};
