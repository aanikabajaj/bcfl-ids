"""Receipts on the chain for a device's proof submissions (blockchain/contracts/ProofReceipts.sol): they show whether a device had
its proofs before the server recorded the round."""
from __future__ import annotations

import json

from .config import BLOCKCHAIN_DIR

ARTIFACT = BLOCKCHAIN_DIR / "artifacts" / "contracts" / "ProofReceipts.sol" / "ProofReceipts.json"


def _artifact() -> dict:
    return json.loads(ARTIFACT.read_text())


def _connect(rpc_url: str):
    from web3 import HTTPProvider, Web3

    return Web3(HTTPProvider(rpc_url, request_kwargs={"timeout": 30}))


def deploy(ledger) -> str:
    art = _artifact()
    tx = ledger.w3.eth.contract(abi=art["abi"], bytecode=art["bytecode"]).constructor().transact({"from": ledger.account})
    return ledger.w3.eth.wait_for_transaction_receipt(tx, timeout=60).contractAddress


def post(rpc_url: str, address: str, ledger_address: str, round_no: int, client: int, submission: str, signature: bytes) -> int:
    """Sent by the device itself, from its own account of the local chain. Returns the block it was mined in."""
    w3 = _connect(rpc_url)
    contract = w3.eth.contract(address=address, abi=_artifact()["abi"])
    tx = contract.functions.post(ledger_address, round_no, client, bytes.fromhex(submission[2:]), signature).transact({"from": w3.eth.accounts[client]})
    receipt = w3.eth.wait_for_transaction_receipt(tx, timeout=120)
    if receipt.status != 1:
        raise RuntimeError("the receipts contract refused the post")
    return receipt.blockNumber


def timing(w3, address: str, ledger, round_no: int, client: int, submission: str) -> str:
    """'before': posted before the ledger recorded this device's verdict. 'after': posted later. 'absent': no receipt for this
    submission. 'untrusted': the address does not hold the receipts contract."""
    art = _artifact()
    if w3.eth.get_code(address).hex().removeprefix("0x") != art["deployedBytecode"].removeprefix("0x"):
        return "untrusted"
    held, block = w3.eth.contract(address=address, abi=art["abi"]).functions.receipts(ledger.address, round_no, client).call()
    if not block or "0x" + held.hex().removeprefix("0x") != submission:
        return "absent"
    logs = ledger.contract.events.ScoreRecorded.get_logs(from_block=0, argument_filters={"round": round_no, "client": client})
    return "before" if logs and block < logs[0]["blockNumber"] else "after"
