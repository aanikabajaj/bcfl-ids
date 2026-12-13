"""A signing wallet for a chain that has no locally-unlocked accounts (unlike the project's own local Hardhat
node, where `w3.eth.accounts[0]` is a test account the node itself can sign for). A public testnet like Sepolia
has no such thing: every transaction must be signed with a real private key before it is sent.

Set BCFL_CHAIN_PRIVATE_KEY (a hex private key, with or without "0x") to use one - real_device/make_wallet.py
generates a fresh, throwaway one for exactly this purpose and saves it to a gitignored file, never printed or
committed. With no key set, this is a no-op: callers get `w3.eth.accounts[0]` back, exactly as before, so the
project's local-chain demos are unaffected.
"""
from __future__ import annotations

import os


def ensure_signing(w3):
    """Returns (w3, address): the same w3, with signing middleware injected if a key is set, and the address every
    caller should use in place of `w3.eth.accounts[0]` (which a chain like Sepolia does not have)."""
    pk = os.environ.get("BCFL_CHAIN_PRIVATE_KEY")
    if not pk:
        return w3, w3.eth.accounts[0]
    from eth_account import Account
    from web3.middleware import SignAndSendRawMiddlewareBuilder

    acct = Account.from_key(pk)
    w3.middleware_onion.inject(SignAndSendRawMiddlewareBuilder.build(acct), layer=0)
    w3.eth.default_account = acct.address
    return w3, acct.address
