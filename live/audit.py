"""Signed updates, a content-addressed store and a re-check for live federated rounds. Off unless asked for.

During a run the coordinator keeps, in `RunAudit`: every update and global model in the store under the hash that goes on
the ledger, and each device's signature over its update. The coordinator refuses an update that is not signed with the
device's key. Afterwards `recheck_live` replays every round from the ledger and the store with the coordinator's own
gating code and compares the verdicts and the model.

The error statistics each device reports are signed and kept too, so the voted threshold and the retention guard can be
recomputed. With a chain, the batched contract also checks each update's signature. Not re-checked: local re-baselining
(it does not pass through the coordinator), and whether a device was left out of a round (live devices come and go). The
threshold is not anchored on the ledger, so it is compared with what the run itself recorded.
"""
from __future__ import annotations

import json
import tempfile
from pathlib import Path

import numpy as np
import torch

from bcfl_ae.detect import DetectParams, agree_threshold
from bcfl_ids.config import REP_CAP, REP_FLOOR, REP_GAIN, REP_LOSS, SCORE_PASS, SimConfig
from bcfl_ids.ledger import canonical_hash, sha256_hex
from bcfl_ids.signing import KIND_STATS, KIND_UPDATE, DeviceKey, random_domain, signed_by
from bcfl_ids.simulator import update_bytes
from bcfl_ids.storage import DEFAULT_IPFS_API, FileMismatch, FileMissing, IpfsClient, UpdateStore, cid_from_hash

from .edge import ClientUpdate

# The coordinator's settings that change a verdict, so the re-check can apply the same ones.
CHECK_SETTINGS = ("anchor_max", "peer_min", "rank_min", "attack_gap", "attack_min", "anchor_primary")
MODEL_TOLERANCE = 1e-5


def settings_of(coord) -> dict:
    return {
        "cfg": coord.cfg.to_dict(), **{name: getattr(coord, name) for name in CHECK_SETTINGS},
        "vote": {"params": dict(coord.params.__dict__), "trim": coord.cfg.trim if coord.defence.robust_scaler else None, "band": list(coord.threshold_band),
                 "policy": coord.threshold_policy, "initial": coord.initial_threshold, "retention_min": coord.retention_min},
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
        self.proofs = None   # the coordinator's RoundProofs, when updates are proved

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
            "round": round_no, "base": self._keep(coord.w), "model": None, "reports": [], "threshold": None,
            "updates": [{"client": u.device, "hash": self._keep(u.delta), "signature": u.signature.hex(), "rows": int(u.n)} for u in updates],
        })

    def proof_record(self, round_no: int, record: dict) -> None:
        """The full verdict record, proofs included; its hash is what the ledger holds."""
        self._round(round_no).setdefault("records", []).append(json.loads(json.dumps(record)))

    def model_published(self, round_no: int, weights: torch.Tensor) -> None:
        digest = self._keep(weights)
        for r in self.rounds:
            if r["round"] == round_no:
                r["model"] = digest

    def _round(self, round_no: int) -> dict | None:
        return next((r for r in self.rounds if r["round"] == round_no), None)

    def reports(self, round_no: int, reports: list[tuple[int, dict, bytes | None]]) -> list[dict]:
        """Keep the reports signed by their device; only those take part in the threshold vote and the guard."""
        listed, good = self._round(round_no), []
        for device, report, signature in reports:
            address = self.addresses.get(device)
            if listed is not None and address and signed_by(address, signature, self.domain, KIND_STATS, round_no, device, canonical_hash(report)):
                listed["reports"].append({"client": device, "report": report, "signature": signature.hex()})
                good.append(report)
            else:
                self.refused.append({"round": round_no, "client": device, "reason": "report not signed with the device's key"})
        return good

    def outcome(self, round_no: int, threshold: float | None) -> None:
        """The threshold published with the round's model, or None when the round published none."""
        listed = self._round(round_no)
        if listed is not None:
            listed["threshold"] = threshold

    def manifest(self) -> dict:
        base = {"domain": self.domain, "initial": self.initial_hash, "settings": self.settings, "rounds": self.rounds, "refused": self.refused}
        return base | ({"zk": self.proofs.summary()} if self.proofs is not None else {})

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


class _Recorded:
    """In a re-check, the proof step's results as the run recorded them."""

    def __init__(self, enforce: str, records: list[dict]) -> None:
        self.enforce, self.fields = enforce, {r["client"]: r.get("zk") for r in records}

    def round(self, round_no, devices, rows, keys, ask) -> dict:
        return {d: self.fields.get(d) for d in devices}


def _check_proofs(proved: dict, listed: dict, by_round: dict, store, chain, problem) -> dict:
    """The proofs of a live run: each record is the one the ledger holds, and its proofs check out as in a distributed run."""
    from bcfl_ids import zk
    from distributed.run import audit_zk

    records = []
    for round_no, listed_round in sorted(listed.items()):
        held = {e["client"]: e["record_hash"].lower().removeprefix("0x") for e in by_round.get(round_no, [])}
        told = {r["client"]: r for r in listed_round.get("records", [])}
        if set(told) != set(held):
            problem(round_no, None, "the manifest does not hold a proof record for every verdict on the ledger")
        for device, rec in told.items():
            if canonical_hash(rec).lower().removeprefix("0x") != held.get(device):
                problem(round_no, device, "the proof record is not the one whose hash is on the ledger")
            records.append(rec)
    layout, key_set, key_problem = zk.audit_layout(zk.LAYOUTS[proved["layout"]], proved["keys"])
    if key_problem:
        problem(0, None, "zero-knowledge: " + key_problem)
    if proved["registry"] and chain is None:
        problem(0, None, "zero-knowledge: the run used a verifier contract and no chain was given to read it")
    result = audit_zk(None, {"records": records, "zk": proved}, store, chain, layout)
    for p in result["problems"]:
        problem(p["round"], p["client"], "zero-knowledge: " + p["problem"])
    return {**result, "key_set": key_set, "enforce": proved["enforce"]}


def _vote(vote: dict, reports: list[dict], any_kept: bool) -> float | None:
    """What the coordinator's finish_round publishes for these reports: a threshold, or None for no new model."""
    if not any_kept or not reports:
        return None
    if vote["retention_min"] is not None:
        ratios = [float(s["alert_ratio"]) for s in reports if s.get("alert_ratio") is not None]
        if len(ratios) >= 2 and float(np.median(ratios)) < vote["retention_min"]:
            return None
    voted = agree_threshold(reports, DetectParams(**vote["params"]), vote["trim"])
    low, high = vote["band"][0] * vote["initial"], vote["band"][1] * vote["initial"]
    return float(vote["initial"] if vote["policy"] == "fixed" else min(max(voted, low), high))


def recheck_live(manifest: dict, entries: list[dict], model_hash_of, store, addresses: dict[int, str], bundle, rows: dict | None = None,
                 ledger_keys: dict[int, str] | None = None, zk_chain=None) -> dict:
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

    if ledger_keys is not None:
        for device, key in sorted(ledger_keys.items()):
            if addresses.get(device) != key:
                problem(0, device, "the ledger does not hold this device's own key")
    expected_base = start
    differ = checked = votes = 0
    proved = manifest.get("zk")
    zk_result = None
    if proved:
        zk_result = _check_proofs(proved, listed, by_round, store, zk_chain, problem)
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
            if proved:   # the same updates are left out again: the proofs themselves are checked above
                coord.proofs = _Recorded(proved["enforce"], listed_round.get("records", []))
                updates.sort(key=lambda u: [x["client"] for x in listed_round["updates"]].index(u.device))
            candidate = coord.begin_round(updates)
            checked += 1
            for e, rec in zip(ledger_rows, coord._pending["records"]):
                if e["score"] != rec["score"]:
                    differ += 1
                    problem(round_no, e["client"], f"the ledger says score {e['score']}, but the stored update gives {rec['score']}")
            reports = []
            for told in listed_round.get("reports", []):
                address = addresses.get(told["client"])
                if not address or not signed_by(address, bytes.fromhex(told["signature"]), manifest["domain"], KIND_STATS, round_no, told["client"], canonical_hash(told["report"])):
                    problem(round_no, told["client"], "a report that is not signed with the device's key")
                reports.append(told["report"])
            expected = _vote(settings["vote"], reports, candidate is not None)
            published, told_threshold = bool(anchored), listed_round.get("threshold")
            votes += 1
            if (expected is not None) != published:
                problem(round_no, None, "the devices' reports do not lead to " + ("publishing a model" if published else "holding the model back"))
            elif expected is not None and (told_threshold is None or abs(expected - told_threshold) > 1e-9 * max(1.0, abs(expected))):
                problem(round_no, None, f"the devices' reports give a threshold of {expected:.6g}, not {told_threshold}")
            if anchored:
                model = load(anchored, round_no, None, "global model")
                if model is not None and (candidate is None or float((candidate - model).abs().max()) > MODEL_TOLERANCE):
                    problem(round_no, None, "rerunning the aggregation does not give the published model")
    return {"valid": not problems and checked > 0, "rounds_checked": checked, "votes_checked": votes, "files_checked": files, "decisions_differ": differ,
            "refused_updates": len(manifest["refused"]), "problems": problems} | ({"zk": zk_result} if proved else {})


def start_verifying(coord, agents: dict, folder: Path, ipfs: bool, proofs: dict | None = None) -> dict:
    """Give every device its own key and attach a RunAudit to the coordinator. Returns what verify_run needs later."""
    from distributed.zkphase import clear_copies

    keys = {d: DeviceKey() for d in agents}
    copies = Path(folder) / "published"
    clear_copies(copies)
    for d, agent in agents.items():
        agent.key, agent.copies = keys[d], copies
    store = UpdateStore(Path(folder) / "store", IpfsClient(DEFAULT_IPFS_API) if ipfs else None)
    coord.attach_audit(RunAudit(store, {d: k.address for d, k in keys.items()}))
    chain_rpc = ""
    if proofs:   # {"mode", "enforce", "prover", "chain_rpc"}: devices also prove their updates in zero knowledge
        from distributed.zkphase import RoundProofs, chain_registry

        chain_rpc = proofs.get("chain_rpc") or ""
        registry = chain_registry(chain_rpc, proofs["mode"]) if chain_rpc else None
        coord.proofs = coord.audit.proofs = RoundProofs(proofs["mode"], proofs.get("enforce", "off"), store, coord.cfg.ratio_max ** 2, coord.cfg.cos_min,
                                                        registry, proofs.get("prover", "snarkjs"))
    return {"keys": keys, "bundle": coord.bundle, "folder": Path(folder), "zk_chain": chain_rpc}


def check_copies(result: dict, folder, domain: str, entries: list[dict], addresses: dict, store, records: list[dict], proved: dict | None) -> None:
    """The devices' own copies against the ledger and the records: an update or a proof that a device signed and the run does not have is
    added to the problems. The same two checks as for the separate programs; a copy cannot show when it was written."""
    from distributed.run import audit_published, audit_sent

    def problem(round_no: int, client: int, text: str) -> None:
        result["problems"].append({"round": round_no, "client": client, "problem": text})
        result["valid"] = False

    result["sent"] = audit_sent(Path(folder), {"domain": domain}, entries, addresses)
    for p in result["sent"]["dropped"]:
        problem(p["round"], p["client"], "the device signed an update for this round that the ledger does not have: lost, late or thrown away")
    if proved:
        from bcfl_ids import zk

        layout = zk.audit_layout(zk.LAYOUTS[proved["layout"]], proved["keys"])[0]
        found = audit_published(Path(folder), {"records": records, "zk": proved, "domain": domain, "chain": None}, store, addresses, layout)
        result.setdefault("zk", {})["published"] = found
        for p in found["problems"]:
            problem(p["round"], p["client"], "zero-knowledge: " + p["problem"])


def verify_run(coord, started: dict) -> dict:
    """Replay the run's rounds. With a batched chain ledger, verdicts, models and keys are read from the contract."""
    audit, ledger = coord.audit, coord.ledger
    audit.save(started["folder"] / "audit.json")
    keys = None
    if getattr(ledger, "contract", None) is not None:
        ledger.flush(60)
        functions = ledger.contract.functions
        entries = ledger.entries
        keys = {d: functions.deviceKey(d).call() for d in {e["client"] for e in entries}}

        def read(round_no: int) -> str | None:
            digest = functions.modelHash(round_no).call().hex().removeprefix("0x")
            return "0x" + digest if digest.strip("0") else None

        source = "the chain"
    else:
        local = getattr(ledger, "mirror", ledger)  # the batched ledger keeps a local copy for when the chain is down
        entries, read = local.entries, {m["round"]: m["model_hash"] for m in local.models}.get
        source = "the server's own ledger (no chain)"
    rows = {"anchor": coord.anchor, "anchor_by_device": coord.anchor_by_device, "attack_rows": coord.attack_rows}
    chain = None
    if started.get("zk_chain"):
        from distributed.zkphase import chain_account

        chain = chain_account(started["zk_chain"])
    result = recheck_live(audit.manifest(), entries, read, audit.store, audit.addresses, started["bundle"], rows, keys, chain)
    check_copies(result, started["folder"], audit.domain, entries, audit.addresses, audit.store,
                 [rec for r in audit.rounds for rec in r.get("records", [])], audit.manifest().get("zk"))
    return {**result, "ledger_read_from": source, "ipfs_files": audit.store.ipfs_files, "local_files": audit.store.local_files}