// SPDX-License-Identifier: MIT
pragma solidity ^0.8.24;

interface IAlignVerifier {
    function verifyProof(uint[2] calldata a, uint[2][2] calldata b, uint[2] calldata c, uint[5] calldata pubSignals) external view returns (bool);
}

/// @title AlignProofRegistry
/// @notice Checks, on chain, zero-knowledge proofs about a device's update, chunk by chunk, and decides from their public numbers
/// whether the update obeys the gate's two rules: its squared length is within the round's bound, and its cosine with the round's
/// reference (the coordinate median of the updates) is at least cosNum / cosDen. The proofs do not hide that a device fails a rule:
/// they show what the committed update is, and the contract does the comparison with plain integers.
/// Public signals of each proof: [commitQ, commitM, energyQ, energyM, dotShifted] (see zk/circuits/norm_align.circom).
/// The verification key inside AlignVerifier comes from a setup made for testing (see docs/ZK_FEASIBILITY.md).
contract AlignProofRegistry {
    struct Reference {
        uint256[] commitments;   // commitment to each chunk of the reference, set by the oracle after the updates are in
        uint256 bound2;          // allowed squared length of an update
        uint256 cosNum;          // minimum cosine = cosNum / cosDen
        uint256 cosDen;
        bool set;
    }

    struct Result {
        uint256[] commitments;   // commitment to each chunk of the update
        uint256 energy;          // squared length of the update
        uint256 refEnergy;       // squared length of the reference
        int256 dot;              // dot product of update and reference
        bool sizeOk;
        bool directionOk;
        bool recorded;
    }

    IAlignVerifier public immutable verifier;
    address public immutable oracle;
    uint256 public immutable chunkOffset;   // chunk size * 2^(2K-2): what the circuit adds to a chunk's dot product so it is never negative
    mapping(uint32 => Reference) private references;
    mapping(uint32 => mapping(uint32 => Result)) private results;

    event ReferenceSet(uint32 indexed round, uint256 chunkCount, uint256 bound2);
    event ProofsRecorded(uint32 indexed round, uint32 indexed client, bool sizeOk, bool directionOk);

    error NotOracle();
    error AlreadySet();
    error AlreadyRecorded();
    error NoReference();
    error LengthMismatch();
    error BadProof(uint256 chunk);
    error WrongReference(uint256 chunk);

    constructor(address verifierAddress, uint256 chunkOffset_) {
        verifier = IAlignVerifier(verifierAddress);
        oracle = msg.sender;
        chunkOffset = chunkOffset_;
    }

    function setReference(uint32 round, uint256[] calldata commitments, uint256 bound2, uint256 cosNum, uint256 cosDen) external {
        if (msg.sender != oracle) revert NotOracle();
        if (references[round].set) revert AlreadySet();
        if (commitments.length == 0 || cosDen == 0) revert LengthMismatch();
        references[round] = Reference(commitments, bound2, cosNum, cosDen, true);
        emit ReferenceSet(round, commitments.length, bound2);
    }

    /// @notice All of one device's proofs for a round. One proof that does not verify, or that was made against another reference,
    /// refuses the whole call. A proof that verifies for an update that breaks a rule is recorded, with the rule it breaks.
    function recordProofs(uint32 round, uint32 client, uint[2][] calldata a, uint[2][2][] calldata b, uint[2][] calldata c, uint[5][] calldata pub) external {
        if (msg.sender != oracle) revert NotOracle();
        Reference storage ref = references[round];
        if (!ref.set) revert NoReference();
        if (results[round][client].recorded) revert AlreadyRecorded();
        if (a.length != ref.commitments.length || a.length != b.length || a.length != c.length || a.length != pub.length) revert LengthMismatch();
        Result storage result = results[round][client];
        result.recorded = true;
        int256 dot = 0;
        for (uint256 i = 0; i < a.length; i++) {
            if (!verifier.verifyProof(a[i], b[i], c[i], pub[i])) revert BadProof(i);
            if (pub[i][1] != ref.commitments[i]) revert WrongReference(i);
            result.commitments.push(pub[i][0]);
            result.energy += pub[i][2];
            result.refEnergy += pub[i][3];
            dot += int256(pub[i][4]) - int256(chunkOffset);
        }
        result.dot = dot;
        result.sizeOk = result.energy <= ref.bound2;
        // cosine >= cosNum / cosDen  <=>  dot >= 0 and cosDen^2 * dot^2 >= cosNum^2 * energy * refEnergy (a cosine is undefined for a zero vector)
        uint256 d = dot > 0 ? uint256(dot) : 0;
        result.directionOk = dot > 0 && result.energy > 0 && result.refEnergy > 0
            && ref.cosDen * ref.cosDen * d * d >= ref.cosNum * ref.cosNum * result.energy * result.refEnergy;
        emit ProofsRecorded(round, client, result.sizeOk, result.directionOk);
    }

    function referenceOf(uint32 round) external view returns (uint256[] memory commitments, uint256 bound2, uint256 cosNum, uint256 cosDen) {
        Reference storage ref = references[round];
        return (ref.commitments, ref.bound2, ref.cosNum, ref.cosDen);
    }

    function resultOf(uint32 round, uint32 client) external view returns (uint256[] memory commitments, uint256 energy, uint256 refEnergy, int256 dot, bool sizeOk, bool directionOk, bool recorded) {
        Result storage r = results[round][client];
        return (r.commitments, r.energy, r.refEnergy, r.dot, r.sizeOk, r.directionOk, r.recorded);
    }
}
