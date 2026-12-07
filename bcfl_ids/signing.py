"""Device signatures, so the server cannot make up or swap what a device sent.

Each device holds its own private key. It signs the hash of what it sends, bound to the ledger it is for, the round and its own id.
The ledger knows the matching address from registration and accepts the hash only with that signature. What this rests on: the key
registered for a device really is that device's, so whoever audits a run must get the devices' addresses from the devices, not from
the server.
"""
from __future__ import annotations

import os

from eth_account import Account
from eth_account.messages import encode_defunct
from web3 import Web3

KIND_UPDATE = 1  # a model update, signed for one round
KIND_STATS = 2  # feature statistics, signed once, round 0
KIND_EDGES = 3  # quantiles for the binned detector, signed once, round 0
KIND_PROOF = 4  # the zero-knowledge proofs a device made for its update in one round (only the zero-knowledge step uses it)


def random_domain() -> str:
    """Stands in for the contract address on the in-memory ledger, so a signature cannot be reused on another ledger."""
    return Web3.to_checksum_address("0x" + os.urandom(20).hex())


def digest(domain: str, kind: int, round_no: int, client_id: int, content_hash: str) -> bytes:
    """The 32 bytes a device signs. blockchain/contracts/TrustLayer.sol builds the same value."""
    return bytes(Web3.solidity_keccak(["address", "uint8", "uint32", "uint32", "bytes32"], [domain, kind, round_no, client_id, bytes.fromhex(content_hash[2:])]))


class DeviceKey:
    """A device's key pair. The private part never leaves this object."""

    def __init__(self, secret: bytes | None = None) -> None:
        self._account = Account.from_key(secret) if secret else Account.create()
        self.address: str = self._account.address

    def sign(self, domain: str, kind: int, round_no: int, client_id: int, content_hash: str) -> bytes:
        return bytes(self._account.sign_message(encode_defunct(primitive=digest(domain, kind, round_no, client_id, content_hash))).signature)


def signed_by(address: str, signature: bytes | None, domain: str, kind: int, round_no: int, client_id: int, content_hash: str) -> bool:
    if not signature or len(signature) != 65:
        return False
    try:
        return Account.recover_message(encode_defunct(primitive=digest(domain, kind, round_no, client_id, content_hash)), signature=signature) == address
    except Exception:  # a malformed signature is simply not a signature
        return False
