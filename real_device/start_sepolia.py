"""Point the real-device dashboard's chain at the public Sepolia testnet instead of the local Hardhat chain,
using the throwaway wallet real_device/make_wallet.py created. IPFS still runs locally (private, offline) -
only the chain becomes a real, external, publicly-visible network.

    python -m real_device.start_sepolia

Prints the private key into this process's own environment only (BCFL_CHAIN_PRIVATE_KEY), then starts the local
IPFS node the same way real_device/start_backing.py does, and prints the chain_rpc to use. Everything this
wallet ever sends is real, on a public test network - test ETH, no monetary value, but a permanent public record.
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

WALLET = Path(__file__).resolve().parent / "sepolia_wallet.json"
SEPOLIA_RPC = "https://ethereum-sepolia-rpc.publicnode.com"

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import start_demo as sd  # noqa: E402


def main() -> None:
    if not WALLET.exists():
        raise SystemExit("No wallet yet. Run: python -m real_device.make_wallet")
    wallet = json.loads(WALLET.read_text())
    os.environ["BCFL_CHAIN_PRIVATE_KEY"] = wallet["private_key"]

    from web3 import Web3

    w3 = Web3(Web3.HTTPProvider(SEPOLIA_RPC, request_kwargs={"timeout": 10}))
    if not w3.is_connected():
        raise SystemExit(f"Could not reach {SEPOLIA_RPC}")
    balance = w3.eth.get_balance(wallet["address"])
    print(f"Wallet {wallet['address']}: {w3.from_wei(balance, 'ether')} Sepolia ETH")
    if balance == 0:
        print("No balance yet - fund the address above from a faucet first.")
        return

    sd.LOGS.mkdir(exist_ok=True)
    ipfs_procs: list = []
    sd.start_ipfs(ipfs_procs)
    print(f"chain_rpc={SEPOLIA_RPC}")
    print(f"ipfs_api={'http://127.0.0.1:%d' % sd.IPFS_API_PORT if sd.port_open(sd.IPFS_API_PORT) else ''}")
    print("Press Ctrl-C to stop.")
    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        pass
    finally:
        sd.stop_all(ipfs_procs)


if __name__ == "__main__":
    main()
