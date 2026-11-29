"""Trust ledger. InMemoryLedger mirrors the TrustLayer contract rule for rule.

The chain-backed ledger lives in chain.py; a test confirms both give identical reputations.
"""
from __future__ import annotations

import hashlib
import json

from .config import REP_CAP, REP_FLOOR, REP_GAIN, REP_LOSS, REP_PROBATION, REP_START, SCORE_PASS


def sha256_hex(data: bytes) -> str:
    return "0x" + hashlib.sha256(data).hexdigest()


def canonical_hash(record: dict) -> str:
    """Hash of a trust record in canonical JSON, so anyone can recompute it."""
    return sha256_hex(json.dumps(record, sort_keys=True, separators=(",", ":")).encode())


class InMemoryLedger:
    backend = "memory"

    def __init__(self) -> None:
        self.rep: dict[int, int] = {}
        self.entries: list[dict] = []
        self.models: list[dict] = []
        self._recorded: set[tuple[int, int]] = set()
        self.scale: dict | None = None  # {"scale_hash", "stats": {client: hash}}, once anchored
        self.edges: dict | None = None  # {"edges_hash", "parts": {client: hash}}, only for a binned detector
        self.device_keys: dict[int, str] = {}  # client -> address, for clients that sign what they send
        self._domain: str | None = None

    @property
    def domain(self) -> str:
        """What device signatures are bound to (the contract address, on a chain)."""
        if self._domain is None:
            from .signing import random_domain

            self._domain = random_domain()
        return self._domain

    def _check_signature(self, client_id: int, signature: bytes | None, kind: int, round_no: int, content_hash: str) -> None:
        key = self.device_keys.get(client_id)
        if key is None:
            return
        from .signing import signed_by

        if not signed_by(key, signature, self.domain, kind, round_no, client_id, content_hash):
            raise ValueError("this client's signature is missing or does not match its key")

    def register(self, client_id: int, key: str | None = None) -> None:
        if client_id in self.rep:
            raise ValueError("client already registered")
        self.rep[client_id] = REP_START
        if key:
            self.device_keys[client_id] = key

    def submit(self, round_no: int, client_id: int, score: int, update_hash: str, record_hash: str, signature: bytes | None = None) -> dict:
        if client_id not in self.rep:
            raise ValueError("client not registered")
        if not 0 <= score <= 100:
            raise ValueError("score out of range")
        if (round_no, client_id) in self._recorded:
            raise ValueError("this client already has a verdict for this round")
        self._check_signature(client_id, signature, 1, round_no, update_hash)  # 1: signing.KIND_UPDATE
        self._recorded.add((round_no, client_id))
        accepted = score >= SCORE_PASS
        before = self.rep[client_id]
        after = min(REP_CAP, before + REP_GAIN) if accepted else max(REP_FLOOR, before - REP_LOSS)
        self.rep[client_id] = after
        entry = {
            "round": round_no, "client": client_id, "score": score, "accepted": accepted,
            "rep_before": before, "rep_after": after, "update_hash": update_hash, "record_hash": record_hash,
        }
        self.entries.append(entry)
        return entry

    def anchor_model(self, round_no: int, model_hash: str) -> None:
        self.models.append({"round": round_no, "model_hash": model_hash})

    def anchor_scale(self, stats: dict[int, str], scale_hash: str, signatures: dict[int, bytes] | None = None) -> None:
        if self.scale is not None:
            raise ValueError("the feature scale is already anchored")
        if not stats or any(c not in self.rep for c in stats):
            raise ValueError("feature statistics must come from registered clients")
        for client_id, content_hash in stats.items():
            self._check_signature(client_id, (signatures or {}).get(client_id), 2, 0, content_hash)  # 2: signing.KIND_STATS
        self.scale = {"scale_hash": scale_hash, "stats": dict(stats)}

    def anchor_edges(self, parts: dict[int, str], edges_hash: str, signatures: dict[int, bytes] | None = None) -> None:
        if self.edges is not None:
            raise ValueError("the bin edges are already anchored")
        if not parts or any(c not in self.rep for c in parts):
            raise ValueError("bin edges must come from registered clients")
        for client_id, content_hash in parts.items():
            self._check_signature(client_id, (signatures or {}).get(client_id), 3, 0, content_hash)  # 3: signing.KIND_EDGES
        self.edges = {"edges_hash": edges_hash, "parts": dict(parts)}

    def reputation(self, client_id: int) -> int:
        return self.rep[client_id]

    def on_probation(self, client_id: int) -> bool:
        return self.rep[client_id] < REP_PROBATION
