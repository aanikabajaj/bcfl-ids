// SPDX-License-Identifier: MIT
pragma solidity ^0.8.24;

/// @title TrustLayer
/// @notice Tamper-evident record of the federated server's trust decisions.
/// The server is the only oracle, so this contract makes its verdicts auditable after the
/// fact; it does not decentralise the scoring itself.
contract TrustLayer {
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
        bytes32 updateHash; // hash of the client's model update
        bytes32 recordHash; // hash of the full trust explanation record
    }

    address public immutable oracle;
    mapping(uint32 => uint8) public reputation; // 0 means not registered
    uint32[] public clients;
    Entry[] private entries;
    mapping(uint32 => bytes32) public modelHash; // round => hash of the global model
    uint32 public latestRound;
    bytes32 public scaleHash; // hash of the shared feature scale, 0 until anchored
    mapping(uint32 => bytes32) public statsHash; // client => hash of the feature statistics it contributed
    uint32[] private scaleClients;
    mapping(uint32 => address) public deviceKey; // set only for clients that sign what they send
    uint8 public constant KIND_UPDATE = 1;
    uint8 public constant KIND_STATS = 2;
    mapping(uint32 => mapping(uint32 => bool)) public recorded; // round => client => verdict already stored

    // Bin edges, only for a detector that splits each feature into ranges; anchored once, like the scale.
    uint8 public constant KIND_EDGES = 3;
    bytes32 public edgesHash;
    mapping(uint32 => bytes32) public edgesPartHash; // client => hash of the quantiles it contributed
    uint32[] private edgeClients;

    event ClientRegistered(uint32 indexed client);
    event ScoreRecorded(uint32 indexed round, uint32 indexed client, uint8 score, bool accepted, uint8 repAfter, bytes32 updateHash, bytes32 recordHash);
    event ModelAnchored(uint32 indexed round, bytes32 modelHash);

    error NotOracle();
    error AlreadyRegistered();
    error NotRegistered();
    error ScoreOutOfRange();
    error RoundAlreadyAnchored();
    error AlreadyRecorded();
    error ScaleAlreadyAnchored();
    error BadScale();
    error BadKey();
    error SignatureRequired();
    error BadSignature();
    error EdgesAlreadyAnchored();
    error BadEdges();

    modifier onlyOracle() {
        if (msg.sender != oracle) revert NotOracle();
        _;
    }

    constructor() {
        oracle = msg.sender;
    }

    /// @notice A client registers once, so a punished client cannot wipe its record.
    function registerClient(uint32 client) external onlyOracle {
        _register(client);
    }

    /// @notice Register a client with its own key. From then on its hashes are accepted only with its signature.
    function registerDevice(uint32 client, address key) external onlyOracle {
        if (key == address(0)) revert BadKey();
        _register(client);
        deviceKey[client] = key;
    }

    function _register(uint32 client) internal {
        if (reputation[client] != 0) revert AlreadyRegistered();
        reputation[client] = REP_START;
        clients.push(client);
        emit ClientRegistered(client);
    }

    /// @notice Only the server submits scores, so a client cannot award itself a perfect one.
    function submitScore(uint32 round, uint32 client, uint8 score, bytes32 updateHash, bytes32 recordHash) external onlyOracle {
        if (deviceKey[client] != address(0)) revert SignatureRequired();
        _submit(round, client, score, updateHash, recordHash);
    }

    /// @notice The verdict on an update whose hash the device itself signed. The server cannot put another update in its place.
    function submitSigned(uint32 round, uint32 client, uint8 score, bytes32 updateHash, bytes32 recordHash, bytes calldata signature) external onlyOracle {
        _verify(KIND_UPDATE, round, client, updateHash, signature);
        _submit(round, client, score, updateHash, recordHash);
    }

    function _verify(uint8 kind, uint32 round, uint32 client, bytes32 content, bytes calldata signature) internal view {
        address key = deviceKey[client];
        if (key == address(0) || signature.length != 65) revert BadSignature();
        bytes32 message = keccak256(abi.encodePacked(address(this), kind, round, client, content));
        bytes32 signed = keccak256(abi.encodePacked("\x19Ethereum Signed Message:\n32", message));
        if (ecrecover(signed, uint8(signature[64]), bytes32(signature[0:32]), bytes32(signature[32:64])) != key) revert BadSignature();
    }

    function _submit(uint32 round, uint32 client, uint8 score, bytes32 updateHash, bytes32 recordHash) internal {
        uint8 before = reputation[client];
        if (before == 0) revert NotRegistered();
        if (score > 100) revert ScoreOutOfRange();
        // One verdict per client per round, so a repeat cannot move a reputation twice.
        if (recorded[round][client]) revert AlreadyRecorded();
        recorded[round][client] = true;
        bool accepted = score >= SCORE_PASS;
        uint8 next;
        if (accepted) {
            // A client on probation can earn its way back with good updates.
            next = before + REP_GAIN > REP_CAP ? REP_CAP : before + REP_GAIN;
        } else {
            // Reputation stops at 1, because 0 means not registered.
            next = before <= REP_FLOOR + REP_LOSS ? REP_FLOOR : before - REP_LOSS;
        }
        reputation[client] = next;
        entries.push(Entry(round, client, score, accepted, before, next, updateHash, recordHash));
        emit ScoreRecorded(round, client, score, accepted, next, updateHash, recordHash);
    }

    /// @notice Pin the global model of a round. It cannot be replaced afterwards.
    function anchorModel(uint32 round, bytes32 hash) external onlyOracle {
        if (modelHash[round] != bytes32(0)) revert RoundAlreadyAnchored();
        modelHash[round] = hash;
        if (round > latestRound) latestRound = round;
        emit ModelAnchored(round, hash);
    }

    /// @notice Pin the feature scale and the statistics it was computed from, once, so an auditor can recompute it.
    function anchorScale(uint32[] calldata ids, bytes32[] calldata hashes, bytes32 hash) external onlyOracle {
        for (uint256 i = 0; i < ids.length; i++) {
            if (deviceKey[ids[i]] != address(0)) revert SignatureRequired();
        }
        _anchorScale(ids, hashes, hash);
    }

    /// @notice The same, with each device's signature over its own statistics.
    function anchorSignedScale(uint32[] calldata ids, bytes32[] calldata hashes, bytes32 hash, bytes[] calldata signatures) external onlyOracle {
        if (ids.length != hashes.length || ids.length != signatures.length) revert BadScale();
        for (uint256 i = 0; i < ids.length; i++) {
            _verify(KIND_STATS, 0, ids[i], hashes[i], signatures[i]);
        }
        _anchorScale(ids, hashes, hash);
    }

    function _anchorScale(uint32[] calldata ids, bytes32[] calldata hashes, bytes32 hash) internal {
        if (scaleHash != bytes32(0)) revert ScaleAlreadyAnchored();
        if (ids.length == 0 || ids.length != hashes.length || hash == bytes32(0)) revert BadScale();
        for (uint256 i = 0; i < ids.length; i++) {
            if (reputation[ids[i]] == 0) revert NotRegistered();
            if (statsHash[ids[i]] != bytes32(0) || hashes[i] == bytes32(0)) revert BadScale();
            statsHash[ids[i]] = hashes[i];
            scaleClients.push(ids[i]);
        }
        scaleHash = hash;
    }

    function scaleRecord() external view returns (bytes32 hash, uint32[] memory ids, bytes32[] memory hashes) {
        hashes = new bytes32[](scaleClients.length);
        for (uint256 i = 0; i < scaleClients.length; i++) hashes[i] = statsHash[scaleClients[i]];
        return (scaleHash, scaleClients, hashes);
    }

    /// @notice Pin the shared bin edges and each device's contribution to them, once.
    function anchorEdges(uint32[] calldata ids, bytes32[] calldata hashes, bytes32 hash) external onlyOracle {
        for (uint256 i = 0; i < ids.length; i++) {
            if (deviceKey[ids[i]] != address(0)) revert SignatureRequired();
        }
        _anchorEdges(ids, hashes, hash);
    }

    /// @notice The same, with each device's signature over its own contribution.
    function anchorSignedEdges(uint32[] calldata ids, bytes32[] calldata hashes, bytes32 hash, bytes[] calldata signatures) external onlyOracle {
        if (ids.length != hashes.length || ids.length != signatures.length) revert BadEdges();
        for (uint256 i = 0; i < ids.length; i++) {
            _verify(KIND_EDGES, 0, ids[i], hashes[i], signatures[i]);
        }
        _anchorEdges(ids, hashes, hash);
    }

    function _anchorEdges(uint32[] calldata ids, bytes32[] calldata hashes, bytes32 hash) internal {
        if (edgesHash != bytes32(0)) revert EdgesAlreadyAnchored();
        if (ids.length == 0 || ids.length != hashes.length || hash == bytes32(0)) revert BadEdges();
        for (uint256 i = 0; i < ids.length; i++) {
            if (reputation[ids[i]] == 0) revert NotRegistered();
            if (edgesPartHash[ids[i]] != bytes32(0) || hashes[i] == bytes32(0)) revert BadEdges();
            edgesPartHash[ids[i]] = hashes[i];
            edgeClients.push(ids[i]);
        }
        edgesHash = hash;
    }

    function edgesRecord() external view returns (bytes32 hash, uint32[] memory ids, bytes32[] memory hashes) {
        hashes = new bytes32[](edgeClients.length);
        for (uint256 i = 0; i < edgeClients.length; i++) hashes[i] = edgesPartHash[edgeClients[i]];
        return (edgesHash, edgeClients, hashes);
    }

    function onProbation(uint32 client) external view returns (bool) {
        uint8 rep = reputation[client];
        return rep != 0 && rep < REP_PROBATION;
    }

    function entryCount() external view returns (uint256) {
        return entries.length;
    }

    function entryAt(uint256 index) external view returns (Entry memory) {
        return entries[index];
    }

    /// @notice The whole ledger in one call, so an auditor can check every record at once.
    function allEntries() external view returns (Entry[] memory) {
        return entries;
    }

    function clientCount() external view returns (uint256) {
        return clients.length;
    }
}
