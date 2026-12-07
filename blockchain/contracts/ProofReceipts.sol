// SPDX-License-Identifier: MIT
pragma solidity ^0.8.24;

interface IDeviceKeys {
    function deviceKey(uint32 client) external view returns (address);
}

/// @title ProofReceipts
/// @notice When did a device have its proofs? A device posts the hash of what it is about to hand to the server, signed with the key
/// registered for it in the ledger contract. The block number then shows whether that was before the server recorded the round.
/// Anyone may send the transaction, only the device's signature counts, and a receipt is never replaced.
contract ProofReceipts {
    uint8 public constant KIND_PROOF = 4;

    struct Receipt {
        bytes32 submission;
        uint64 blockNumber;
    }

    mapping(address => mapping(uint32 => mapping(uint32 => Receipt))) public receipts; // ledger => round => client

    error BadSignature();
    error AlreadyPosted();

    function post(address ledger, uint32 round, uint32 client, bytes32 submission, bytes calldata signature) external {
        address key = IDeviceKeys(ledger).deviceKey(client);
        if (key == address(0) || signature.length != 65) revert BadSignature();
        bytes32 message = keccak256(abi.encodePacked(ledger, KIND_PROOF, round, client, submission));
        bytes32 signed = keccak256(abi.encodePacked("\x19Ethereum Signed Message:\n32", message));
        if (ecrecover(signed, uint8(signature[64]), bytes32(signature[0:32]), bytes32(signature[32:64])) != key) revert BadSignature();
        if (receipts[ledger][round][client].blockNumber != 0) revert AlreadyPosted();
        receipts[ledger][round][client] = Receipt(submission, uint64(block.number));
    }
}
