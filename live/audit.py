"""Signed updates, a content-addressed store and a re-check for live federated rounds. Off unless asked for.

During a run the coordinator keeps, in `RunAudit`: every update and global model in the store under the hash that goes on
the ledger, and each device's signature over its update. The coordinator refuses an update that is not signed with the
device's key. Afterwards `recheck_live` replays every round from the ledger and the store with the coordinator's own
gating code and compares the verdicts and the model.

Unlike the dataset system, the batched contract does not check signatures: an auditor does, from the manifest. Not
re-checked: the voted threshold and the retention guard (they rest on reports that are not stored), local re-baselining
(it does not pass through the coordinator), and whether a device was left out of a round (live devices come and go).
"""
from __future__ import annotations

import json
import tempfile
from pathlib import Path

import numpy as np
import torch

from bcfl_ids.config import REP_CAP, REP_FLOOR, REP_GAIN, REP_LOSS, SCORE_PASS, SimConfig
from bcfl_ids.ledger import sha256_hex
from bcfl_ids.signing import KIND_UPDATE, random_domain, signed_by
from bcfl_ids.simulator import update_bytes
from bcfl_ids.storage import FileMismatch, FileMissing, cid_from_hash

from .edge import ClientUpdate

# The coordinator's settings that change a verdict, so the re-check can apply the same ones.
CHECK_SETTINGS = ("anchor_max", "peer_min", "rank_min", "attack_gap", "attack_min", "anchor_primary")
MODEL_TOLERANCE = 1e-5


def settings_of(coord) -> dict:
    return {
        "cfg": coord.cfg.to_dict(), **{name: getattr(coord, name) for name in CHECK_SETTINGS},
        "uses": {"trusted_rows": coord.anchor is not None, "own_trusted_rows": bool(coord.anchor_by_device), "attack_rows": coord.attack_rows is not None},
    }


class RunAudit:
    def __init__(self, store, addresses: dict[int, str]) -> None:
        self.store = store
        self.addresses = {int(d): a for d, a in addresses.items()}  # as the devices published them
        self.domain = random_domain()  # binds every signature to this run
        self.rounds: list[dict] = []
        self.refused: list[dict] = []
        self.initial_hash: str | None = None
        self.settings: dict = {}

    def _keep(self, weights: torch.Tensor) -> str:
        data = update_bytes(weights)
        self.store.put(data)
        return sha256_hex(data)

    def accept(self, round_no: int, updates: list[ClientUpdate]) -> list[ClientUpdate]:
        """The updates that carry their device's signature. The rest never reach the gate."""
        good = []
        for u in updates:
            address = self.addresses.get(u.device)
            if address and signed_by(address, u.signature, self.domain, KIND_UPDATE, round_no, u.device, sha256_hex(update_bytes(u.delta))):
                good.append(u)
            else:
                self.refused.append({"round": round_no, "client": u.device, "reason": "update not signed with the device's key"})
        return good

    def start_round(self, round_no: int, coord, updates: list[ClientUpdate]) -> None:
        if self.initial_hash is None:
            self.initial_hash = self._keep(coord.w)
            self.settings = settings_of(coord)
        self.rounds.append({
            "round": round_no, "base": self._keep(coord.w), "model": None,
            "updates": [{"client": u.device, "hash": self._keep(u.delta), "signature": u.signature.hex(), "rows": int(u.n)} for u in updates],
        })

    def model_published(self, round_no: int, weights: torch.Tensor) -> None:
        digest = self._keep(weights)
        for r in self.rounds:
            if r["round"] == round_no:
                r["model"] = digest

    def manifest(self) -> dict:
        return {"domain": self.domain, "initial": self.initial_hash, "settings": self.settings, "rounds": self.rounds, "refused": self.refused}

    def save(self, path: Path) -> None:
        Path(path).write_text(json.dumps(self.manifest(), indent=1))


class _Replay:
    """The ledger as the re-check needs it: reputations as the real ledger had them before each verdict."""

    def __init__(self) -> None:
        self.before: dict[int, int] = {}
        self.models: list[dict] = []

    def register(self, client_id: int) -> None:
        pass

    def reputation(self, client_id: int) -> int:
        return self.before[client_id]

    def submit(self, round_no: int, client_id: int, score: int, update_hash: str, record_hash: str) -> dict:
        before = self.before[client_id]
        after = min(REP_CAP, before + REP_GAIN) if score >= SCORE_PASS else max(REP_FLOOR, before - REP_LOSS)
        return {"rep_before": before, "rep_after": after}


def recheck_live(manifest: dict, entries: list[dict], model_hash_of, store, addresses: dict[int, str], bundle, rows: dict | None = None) -> dict:
    """`entries` and `model_hash_of(round)` come from the ledger, `addresses` from the devices, `bundle` is the model the
    run started from. `rows` ({"anchor", "anchor_by_device", "attack_rows"}) are the coordinator's trusted rows, if it used any."""
    from .federation import Coordinator, ModelRegistry  # imported here: federation imports this module's users

    rows = rows or {}
    settings = manifest["settings"]
    if not settings:  # no round reached the gate (for example every one was skipped for lack of drift)
        extra = "" if not entries else " but the ledger has verdicts"
        return {"valid": False, "rounds_checked": 0, "files_checked": 0, "decisions_differ": 0, "refused_updates": len(manifest["refused"]),
                "problems": [{"round": 0, "client": None, "problem": f"no round to re-check{extra}"}]}
    problems: list[dict] = []
    files = 0

    def problem(round_no: int, client, text: str) -> None:
        problems.append({"round": round_no, "client": client, "problem": text})

    def load(digest: str, round_no: int, client, what: str):
        nonlocal files
        try:
            data = store.get(cid_from_hash(digest))
        except FileMismatch:
            problem(round_no, client, f"the stored {what} does not match its hash")
        except FileMissing:
            problem(round_no, client, f"the stored {what} is missing")
        else:
            files += 1
            return torch.from_numpy(np.frombuffer(data, dtype=np.float32).copy())
        return None

    start = sha256_hex(update_bytes(torch.from_numpy(np.asarray(bundle.weights, dtype=np.float32).copy())))
    if manifest["initial"] != start:
        problem(0, None, "the run did not start from the model the auditor expects")
    missing_rows = [name for name, key in (("trusted_rows", "anchor"), ("attack_rows", "attack_rows")) if settings.get("uses", {}).get(name) and rows.get(key) is None]
    if missing_rows:
        problem(0, None, f"the run used {' and '.join(missing_rows)} that were not given to the re-check, so decisions cannot be replayed")

    by_round: dict[int, list[dict]] = {}
    for e in entries:
        by_round.setdefault(e["round"], []).append(e)
    listed = {r["round"]: r for r in manifest["rounds"]}
    for round_no in sorted(set(by_round) - set(listed)):
        problem(round_no, None, "the ledger has verdicts for a round the manifest leaves out")

    expected_base = start
    differ = checked = 0
    with tempfile.TemporaryDirectory() as tmp:
        replay = _Replay()
        coord = Coordinator(bundle, ModelRegistry(Path(tmp) / "registry"), SimConfig(**settings["cfg"]), ledger=replay)
        for name in CHECK_SETTINGS:
            setattr(coord, name, settings[name])
        if rows.get("anchor") is not None:
            coord.set_anchor(rows["anchor"], settings["anchor_max"], by_device=rows.get("anchor_by_device"))
        if rows.get("attack_rows") is not None:
            coord.attack_rows = np.asarray(rows["attack_rows"], dtype=np.float32)

        for round_no, listed_round in sorted(listed.items()):
            ledger_rows = by_round.get(round_no, [])
            signatures = {u["client"]: u for u in listed_round["updates"]}
            if {e["client"] for e in ledger_rows} != set(signatures):
                problem(round_no, None, "the ledger and the manifest do not list the same devices")
            if listed_round["base"] != expected_base:
                problem(round_no, None, "the round did not start from the last published model")
            updates, replay.before = [], {}
            for e in ledger_rows:
                device, told = e["client"], signatures.get(e["client"])
                address = addresses.get(device)
                if not told or not address or not signed_by(address, bytes.fromhex(told["signature"]), manifest["domain"], KIND_UPDATE, round_no, device, e["update_hash"]):
                    problem(round_no, device, "no signature of the device's own key for the update on the ledger")
                delta = load(e["update_hash"], round_no, device, "update")
                if delta is not None:
                    updates.append(ClientUpdate(device, delta, told["rows"] if told else 1))
                    replay.before[device] = e["rep_before"]
            base = load(listed_round["base"], round_no, None, "starting model")
            anchored = model_hash_of(round_no)
            if (listed_round["model"] or None) != (anchored or None):
                problem(round_no, None, "the manifest and the ledger do not give the same model for this round")
            if anchored:
                expected_base = anchored
            if base is None or len(updates) != len(ledger_rows) or not updates or missing_rows:
                continue
            coord.w, coord.round_no = base.clone(), round_no - 1
            candidate = coord.begin_round(updates)
            checked += 1
            for e, rec in zip(ledger_rows, coord._pending["records"]):
                if e["score"] != rec["score"]:
                    differ += 1
                    problem(round_no, e["client"], f"the ledger says score {e['score']}, but the stored update gives {rec['score']}")
            if anchored:
                model = load(anchored, round_no, None, "global model")
                if model is not None and (candidate is None or float((candidate - model).abs().max()) > MODEL_TOLERANCE):
                    problem(round_no, None, "rerunning the aggregation does not give the published model")
    return {"valid": not problems and checked > 0, "rounds_checked": checked, "files_checked": files, "decisions_differ": differ,
            "refused_updates": len(manifest["refused"]), "problems": problems}
