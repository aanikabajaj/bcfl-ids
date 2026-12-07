"""Re-check a run's decisions from its stored files, without trusting anything the server reported.

Comparing records with the chain only shows that nothing changed after the event. A server that lied
when it wrote to the chain passes that test. This fetches every update by its on-chain hash, reruns the
gate and the aggregation, and compares the outcome with what the chain says happened. It also recomputes
the shared feature scale from the statistics each device contributed, and, for a binned detector, the shared
bin edges from the quantiles each device contributed.
"""
from __future__ import annotations

import numpy as np
import torch

from .binning import edges_from_bytes, shared_edges
from .config import DEFENCES, NUM_FEATURES, SCORE_PASS
from .defences import apply_round, gate_round, is_included
from .model import initial_weights
from .scaler import aggregate_pooled, aggregate_robust, scale_from_bytes, stats_from_bytes
from .storage import FileMismatch, FileMissing, cid_from_hash

MODEL_TOLERANCE = 1e-5  # floating-point sums may differ slightly between machines


def _load(store, hex_hash: str) -> torch.Tensor:
    return torch.from_numpy(np.frombuffer(store.get(cid_from_hash(hex_hash)), dtype=np.float32).copy())


def recheck_scale(config: dict, anchored: dict | None, devices: set[int], store) -> tuple[str, int, list[tuple[int | None, str]]]:
    """Is the anchored scale what the anchored statistics give? Returns (state, files read, [(client, problem)])."""
    if anchored is None:
        return "missing", 0, [(None, "no feature scale on the chain")]
    problems: list[tuple[int | None, str]] = [(d, "no feature statistics on the chain for this device, so the scale leaves it out") for d in sorted(devices - set(anchored["stats"]))]
    files = 0

    def fetch(digest: str, client: int | None, what: str) -> bytes | None:
        nonlocal files
        try:
            data = store.get(cid_from_hash(digest))
        except FileMismatch:
            problems.append((client, f"the stored {what} do not match their on-chain hash"))
        except FileMissing:
            problems.append((client, f"the stored {what} are missing"))
        else:
            files += 1
            return data
        return None

    stats = [fetch(digest, client, "feature statistics") for client, digest in sorted(anchored["stats"].items())]
    published = fetch(anchored["scale_hash"], None, "scale values")
    if published is None or any(s is None for s in stats):
        return "not checked", files, problems
    combine = [stats_from_bytes(s) for s in stats]
    expected = aggregate_robust(combine, config["trim"]) if DEFENCES[config["defence"]].robust_scaler else aggregate_pooled(combine)
    recorded = scale_from_bytes(published)
    same = all(a.shape == b.shape and np.allclose(a, b, rtol=1e-7, atol=1e-9) for a, b in ((expected.mean, recorded.mean), (expected.std, recorded.std)))
    if not same:
        problems.append((None, "the feature scale on the chain is not what the devices' statistics give"))
    return ("matches" if same and not problems else "differs"), files, problems


def recheck_edges(config: dict, anchored: dict | None, devices: set[int], store) -> tuple[str, int, list[tuple[int | None, str]]]:
    """Are the anchored bin edges what the devices' quantiles give? Returns (state, files read, [(client, problem)])."""
    if anchored is None:
        return "missing", 0, [(None, "no bin edges on the chain")]
    problems: list[tuple[int | None, str]] = [(d, "no bin edges on the chain from this device, so the shared edges leave it out") for d in sorted(devices - set(anchored["parts"]))]
    files = 0
    loaded = []
    for client, digest in [*sorted(anchored["parts"].items()), (None, anchored["edges_hash"])]:
        try:
            loaded.append(edges_from_bytes(store.get(cid_from_hash(digest)), config["bins"]))
            files += 1
        except FileMismatch:
            problems.append((client, "the stored bin edges do not match their on-chain hash"))
        except FileMissing:
            problems.append((client, "the stored bin edges are missing"))
        except ValueError:
            problems.append((client, "the stored bin edges do not have the shape this run uses"))
    if len(loaded) != len(anchored["parts"]) + 1:
        return "not checked", files, problems
    published = loaded.pop()
    same = all(e.shape == published.shape for e in loaded) and published.shape == (NUM_FEATURES, config["bins"] + 1) and np.allclose(shared_edges(loaded), published, rtol=1e-6, atol=1e-7)
    if not same:
        problems.append((None, "the bin edges on the chain are not what the devices' quantiles give"))
    return ("matches" if same and not problems else "differs"), files, problems


def recheck_signing(entries: list[dict], device_keys: dict, expected_keys: dict | None) -> tuple[str, list[tuple[int, int, str]]]:
    """Does the ledger hold each device's own key, and a verdict from every device in every round? The ledger itself checks each
    signature against the key it holds, so what is left to check is that the key is the device's and that nobody was left out.
    `expected_keys` are the addresses the devices publish. Returns (state, [(round, client, problem)])."""
    problems: list[tuple[int, int, str]] = []
    if expected_keys:
        problems += [(0, d, "the ledger does not hold this device's own key, so the server could sign for it") for d, k in sorted(expected_keys.items()) if device_keys.get(d) != k]
        for round_no in sorted({e["round"] for e in entries}):
            seen = {e["client"] for e in entries if e["round"] == round_no}
            problems += [(round_no, d, "no signed verdict for this device in this round, so its update was left out") for d in sorted(set(expected_keys) - seen)]
        return ("broken" if problems else "enforced"), problems
    signing = {e["client"] for e in entries} & set(device_keys)
    return ("unchecked" if signing else "none"), problems


def recheck_run(config: dict, entries: list[dict], models: list[dict], sizes: dict, store, scale: dict | None,
                device_keys: dict | None = None, expected_keys: dict | None = None, edges: dict | None = None,
                also_excluded: set | None = None) -> dict:
    """`also_excluded`: (round, client) pairs left out of the aggregation for a reason outside the gate (the zero-knowledge enforcement of
    distributed/server.py), which the caller derives from audited records. Default: none, as before."""
    defence = DEFENCES[config["defence"]]
    by_round: dict[int, list[dict]] = {}
    for entry in entries:
        by_round.setdefault(entry["round"], []).append(entry)
    anchored = {m["round"]: m["model_hash"] for m in models}

    problems: list[dict] = []
    rows: list[dict] = []
    files_checked = 0

    def problem(round_no: int, client, text: str) -> None:
        problems.append({"round": round_no, "client": client, "problem": text})

    scale_state, scale_files, scale_problems = recheck_scale(config, scale, {e["client"] for e in entries}, store)
    files_checked += scale_files
    for client, text in scale_problems:
        problem(0, client, text)

    signing_state, signing_problems = recheck_signing(entries, device_keys or {}, expected_keys)
    for round_no, client, text in signing_problems:
        problem(round_no, client, text)

    bins = config.get("bins", 0)
    edges_state = None
    if bins:
        edges_state, edge_files, edge_problems = recheck_edges(config, edges, {e["client"] for e in entries}, store)
        files_checked += edge_files
        for client, text in edge_problems:
            problem(0, client, text)

    # Only the shape of the edges decides how many weights there are, so the replay does not depend on their values.
    previous = initial_weights(config["seed"], torch.zeros(NUM_FEATURES, bins + 1) if bins else None)
    for round_no in sorted(by_round):
        round_entries = by_round[round_no]
        devices = [e["client"] for e in round_entries]
        row = {"round": round_no, "files": 0, "files_expected": len(devices), "decisions_differ": None, "model": "not checked"}
        rows.append(row)
        updates = []
        for entry in round_entries:
            try:
                updates.append(_load(store, entry["update_hash"]))
                row["files"] += 1
                files_checked += 1
            except FileMismatch:
                problem(round_no, entry["client"], "the stored update does not match its on-chain hash")
            except FileMissing:
                problem(round_no, entry["client"], "the stored update is missing")

        expected = anchored.get(round_no)
        model = None
        if expected is None:
            problem(round_no, None, "no model hash on the chain for this round")
        else:
            try:
                model = _load(store, expected)
                files_checked += 1
            except FileMismatch:
                problem(round_no, None, "the stored global model does not match its on-chain hash")
            except FileMissing:
                problem(round_no, None, "the stored global model is missing")

        if len(updates) == len(devices) and devices:
            stack = torch.stack(updates)
            verdicts = gate_round(stack, devices, defence, config["cos_min"], config["ratio_max"], config.get("fog_share", False))
            differ = 0
            keep = []
            for i, (entry, verdict) in enumerate(zip(round_entries, verdicts)):
                if is_included(verdict, defence, entry["rep_before"]) and (round_no, entry["client"]) not in (also_excluded or ()):
                    keep.append(i)
                recorded_pass = entry["score"] >= SCORE_PASS
                if entry["score"] != verdict.score or recorded_pass != verdict.passed:
                    differ += 1
                    says = "accepted" if recorded_pass else "rejected"
                    finds = "accepted" if verdict.passed else "rejected"
                    problem(round_no, entry["client"], f"the chain says score {entry['score']} ({says}), but the stored update gives {verdict.score} ({finds})")
            row["decisions_differ"] = differ
            if model is not None:
                weights = torch.tensor([float(sizes[str(d)] if str(d) in sizes else sizes[d]) for d in devices])
                recomputed = apply_round(previous, stack, keep, weights, defence, config["trim"], config["krum_f"])
                gap = float((recomputed - model).abs().max())
                row["model"] = "matches" if gap <= MODEL_TOLERANCE else "differs"
                row["model_gap"] = gap
                if gap > MODEL_TOLERANCE:
                    problem(round_no, None, f"rerunning the aggregation does not give the recorded global model (largest weight difference {gap:.3g})")
        if model is not None:
            previous = model  # So one bad round does not make every later round look wrong.
    return {
        "valid": not problems and bool(rows), "rounds_checked": len(rows), "files_checked": files_checked,
        "decisions_differ": sum(r["decisions_differ"] or 0 for r in rows), "scale": scale_state, "edges": edges_state, "signatures": signing_state, "problems": problems, "rounds": rows,
    }
