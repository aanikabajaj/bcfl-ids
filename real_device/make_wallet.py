"""Generate a fresh, throwaway wallet for a public testnet (Sepolia), used only to sign the project's own test
transactions there. Saved to a gitignored file, never printed in full and never committed - only the public
address is shown, which is what a faucet needs.

    python -m real_device.make_wallet

Run real_device/start_sepolia.py afterwards, once the address below has some test ETH.
"""
from __future__ import annotations

import json
from pathlib import Path

OUT = Path(__file__).resolve().parent / "sepolia_wallet.json"


def main() -> None:
    if OUT.exists():
        existing = json.loads(OUT.read_text())
        print(f"Already have one: {existing['address']}")
        return
    from eth_account import Account

    acct = Account.create()
    OUT.write_text(json.dumps({"address": acct.address, "private_key": acct.key.hex()}))
    print(f"New wallet address (fund this one with Sepolia test ETH from a faucet):\n  {acct.address}")


if __name__ == "__main__":
    main()
