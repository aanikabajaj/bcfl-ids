// SPDX-License-Identifier: MIT
pragma solidity ^0.8.24;

/// @title TrustLayerBatch
/// @notice The same reputation rules and record format as TrustLayer, with one transaction per round instead of
/// one per client: a federated round with nine clients costs one `commitRound` call, not eleven.
/// The server is still the only oracle; this makes its verdicts auditable, it does not decentralise them.
contract TrustLayerBatch {
    uint8 public constant REP_START = 70;
    uint8 public constant REP_GAIN = 2;
    uint8 public constant REP_LOSS = 10;
    uint8 public constant REP_FLOOR = 1;
    uint8 public constant REP_CAP = 100;
    uint8 public constant REP_PROBATION = 50;
    uint8 public constant SCORE_PASS = 50;

    struct Entry {
        uint32 round;
        uint32 client;
        uint8 score;
        bool accepted;
        uint8 repBefore;
        uint8 repAfter;
        bytes32 updateHash;
        bytes32 recordHash;
    }

    address public immutable oracle;
    mapping(uint32 => uint8) public reputation; // 0 means not registered
    uint32[] public clients;
    Entry[] private entries;
    mapping(uint32 => bytes32) public modelHash;
    uint32 public latestRound;
    mapping(uint32 => mapping(uint32 => bool)) public recorded; // round => client => verdict already stored

    mapping(uint32 => address) public deviceKey; // set only for devices that sign their updates

    struct SignedRow {
        uint32 round;
        uint32 client;
        uint8 score;
        bytes32 updateHash;
        bytes32 recordHash;
        bytes signature;
    }

    event ClientRegistered(uint32 indexed client);
    event RoundCommitted(uint32 indexed round, uint256 entries, bytes32 modelHash);

    error NotOracle();
    error AlreadyRegistered();
    error NotRegistered();
    error ScoreOutOfRange();
    error RoundAlreadyAnchored();
    error LengthMismatch();
    error AlreadyRecorded();
    error BadKey();
    error SignatureRequired();
    error BadSignature();

    modifier onlyOracle() {
        if (msg.sender != oracle) revert NotOracle();
        _;
    }

    constructor() {
        oracle = msg.sender;
    }

    function registerClients(uint32[] calldata ids) external onlyOracle {
        for (uint256 i = 0; i < ids.length; i++) {
            if (reputation[ids[i]] != 0) revert AlreadyRegistered();
            reputation[ids[i]] = REP_START;
            clients.push(ids[i]);
            emit ClientRegistered(ids[i]);
        }
    }

    /// @notice Register devices with their own keys. From then on their updates are accepted only with their signature.
    function registerDevices(uint32[] calldata ids, address[] calldata keys) external onlyOracle {
        if (ids.length != keys.length) revert LengthMismatch();
        for (uint256 i = 0; i < ids.length; i++) {
            if (keys[i] == address(0)) revert BadKey();
            if (reputation[ids[i]] != 0) revert AlreadyRegistered();
            reputation[ids[i]] = REP_START;
            deviceKey[ids[i]] = keys[i];
            clients.push(ids[i]);
            emit ClientRegistered(ids[i]);
        }
    }

    /// @notice `commitRound` for devices that sign: each row carries the device's signature over its update hash,
    /// built as in TrustLayer (this contract, kind 1, round, client, hash).
    function commitSignedRound(uint32 anchorRound, bytes32 model, SignedRow[] calldata rows) external onlyOracle {
        for (uint256 i = 0; i < rows.length; i++) {
            SignedRow calldata r = rows[i];
            _verify(r);
            _record(r.round, r.client, r.score, r.updateHash, r.recordHash);
        }
        _anchor(anchorRound, model);
        emit RoundCommitted(anchorRound, rows.length, model);
    }

    function _verify(SignedRow calldata r) internal view {
        address key = deviceKey[r.client];
        bytes calldata s = r.signature;
        if (key == address(0) || s.length != 65) revert BadSignature();
        bytes32 message = keccak256(abi.encodePacked(address(this), uint8(1), r.round, r.client, r.updateHash));
        bytes32 signed = keccak256(abi.encodePacked("\x19Ethereum Signed Message:\n32", message));
        if (ecrecover(signed, uint8(s[64]), bytes32(s[0:32]), bytes32(s[32:64])) != key) revert BadSignature();
    }

    function _anchor(uint32 anchorRound, bytes32 model) internal {
        if (model != bytes32(0)) {
            if (modelHash[anchorRound] != bytes32(0)) revert RoundAlreadyAnchored();
            modelHash[anchorRound] = model;
            if (anchorRound > latestRound) latestRound = anchorRound;
        }
    }

    /// @notice All trust verdicts of a round plus the hash of the new global model, in one transaction.
    /// A zero `model` skips anchoring (a round that produced no new model still records its verdicts).
    function commitRound(
        uint32 anchorRound,
        bytes32 model,
        uint32[] calldata rounds,
        uint32[] calldata ids,
        uint8[] calldata scores,
        bytes32[] calldata updateHashes,
        bytes32[] calldata recordHashes
    ) external onlyOracle {
        uint256 n = ids.length;
        if (rounds.length != n || scores.length != n || updateHashes.length != n || recordHashes.length != n) revert LengthMismatch();
        for (uint256 i = 0; i < n; i++) {
            if (deviceKey[ids[i]] != address(0)) revert SignatureRequired();
            _record(rounds[i], ids[i], scores[i], updateHashes[i], recordHashes[i]);
        }
        _anchor(anchorRound, model);
        emit RoundCommitted(anchorRound, n, model);
    }

    /// @dev One verdict. Same rules as TrustLayer.submitScore, a test checks both give identical reputations.
    function _record(uint32 round, uint32 client, uint8 score, bytes32 updateHash, bytes32 recordHash) internal {
        uint8 before = reputation[client];
        if (before == 0) revert NotRegistered();
        if (score > 100) revert ScoreOutOfRange();
        // One verdict per client per round, also within a single batch.
        if (recorded[round][client]) revert AlreadyRecorded();
        recorded[round][client] = true;
        bool accepted = score >= SCORE_PASS;
        uint8 next;
        if (accepted) {
            next = before + REP_GAIN > REP_CAP ? REP_CAP : before + REP_GAIN;
        } else {
            next = before <= REP_FLOOR + REP_LOSS ? REP_FLOOR : before - REP_LOSS;
        }
        reputation[client] = next;
        entries.push(Entry(round, client, score, accepted, before, next, updateHash, recordHash));
    }

    function onProbation(uint32 client) external view returns (bool) {
        uint8 rep = reputation[client];
        return rep != 0 && rep < REP_PROBATION;
    }

    function entryCount() external view returns (uint256) {
        return entries.length;
    }

    function allEntries() external view returns (Entry[] memory) {
        return entries;
    }

    function clientCount() external view returns (uint256) {
        return clients.length;
    }
}
