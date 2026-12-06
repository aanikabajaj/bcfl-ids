// SPDX-License-Identifier: MIT
pragma solidity ^0.8.24;

interface INormVerifier {
    function verifyProof(uint[2] calldata a, uint[2][2] calldata b, uint[2] calldata c, uint[2] calldata pubSignals) external view returns (bool);
}

/// @title NormProofRegistry
/// @notice Checks, on chain, zero-knowledge proofs that a device's update is within a size limit, chunk by chunk, and keeps the
/// commitment and the bound each proof was for. The proof shows the update fits the bound; it does not show the update.
/// The verification key inside NormVerifier comes from a setup made for testing (see docs/ZK_FEASIBILITY.md).
/// Public signals of each proof: [commitment, bound2].
contract NormProofRegistry {
    struct Chunk {
        uint256 commitment;
        uint256 bound2;
    }

    INormVerifier public immutable verifier;
    address public immutable oracle;
    mapping(uint32 => mapping(uint32 => Chunk[])) private chunks; // round => client => the chunks, in order
    mapping(uint32 => mapping(uint32 => bool)) public recorded;

    event ProofsRecorded(uint32 indexed round, uint32 indexed client, uint256 chunkCount);

    error NotOracle();
    error AlreadyRecorded();
    error LengthMismatch();
    error BadProof(uint256 chunk);

    constructor(address verifierAddress) {
        verifier = INormVerifier(verifierAddress);
        oracle = msg.sender;
    }

    /// @notice All of one device's proofs for a round. One proof that does not verify refuses the whole call.
    function recordProofs(uint32 round, uint32 client, uint[2][] calldata a, uint[2][2][] calldata b, uint[2][] calldata c, uint[2][] calldata pub) external {
        if (msg.sender != oracle) revert NotOracle();
        if (a.length != b.length || a.length != c.length || a.length != pub.length || a.length == 0) revert LengthMismatch();
        if (recorded[round][client]) revert AlreadyRecorded();
        recorded[round][client] = true;
        for (uint256 i = 0; i < a.length; i++) {
            if (!verifier.verifyProof(a[i], b[i], c[i], pub[i])) revert BadProof(i);
            chunks[round][client].push(Chunk(pub[i][0], pub[i][1]));
        }
        emit ProofsRecorded(round, client, a.length);
    }

    function chunkCount(uint32 round, uint32 client) external view returns (uint256) {
        return chunks[round][client].length;
    }

    function chunkAt(uint32 round, uint32 client, uint256 index) external view returns (uint256 commitment, uint256 bound2) {
        Chunk storage chunk = chunks[round][client][index];
        return (chunk.commitment, chunk.bound2);
    }
}