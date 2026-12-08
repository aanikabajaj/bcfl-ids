"""Start the server, the fog nodes and nine devices as separate programs, then audit the run as an outsider would.

    python -m distributed.run --rounds 5                          proposed defence, honest devices
    python -m distributed.run --defence fog --attack sign_flip --attackers 1,4,7
    python -m distributed.run --chain http://127.0.0.1:8545 --ipfs   (start the chain and IPFS node first)

The auditor takes each device's address from what that device published itself, not from the server. All of this runs
on one computer: it shows that the parts are separate programs with separate keys, not separate machines.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

from bcfl_ids.chain import ChainLedger, audit
from bcfl_ids.config import DEFENCES, DEMO_DIR, DEVICE_IDS, FOG_GROUPS, FOG_OF, ROOT, RUNTIME_DIR
from bcfl_ids.metrics import summarise
from bcfl_ids.model import Detector, load_flat
from bcfl_ids.reverify import recheck_run
from bcfl_ids.scaler import scale_from_bytes
from bcfl_ids.simulator import ClientData, evaluate_cube
from bcfl_ids.storage import DEFAULT_IPFS_API, IpfsClient, UpdateStore, cid_from_hash

from .device import DEVICE_ATTACKS


def _wait_for(path: Path, proc: subprocess.Popen, seconds: float = 120) -> int:
    deadline = time.time() + seconds
    while time.time() < deadline:
        if path.exists():
            return int(path.read_text())
        if proc.poll() is not None:
            break
        time.sleep(0.1)
    raise RuntimeError(f"{path.name} never appeared")


def launch(run_dir: Path, data: Path, defence="proposed", rounds=5, seed=1, batch_size=128, attack="none", attackers=(), chain="", ipfs=False,
           misbehave: dict[int, str] | None = None, threads=1, timeout=300, zk=False, zk_chain=False, zk_ratio=None, zk_slots=2, zk_mode="single", zk_enforce="off", zk_lie_about=(), zk_receipts=False, zk_prover="snarkjs", fog_drop=()) -> dict:
    run_dir.mkdir(parents=True, exist_ok=True)
    for old in (*run_dir.glob("*.port"), *run_dir.glob("published/*.json"), *run_dir.glob("published/proofs/*.json"), *run_dir.glob("published/updates/*.json"), *run_dir.glob("outcome.json")):
        old.unlink()
    common = ["--run-dir", str(run_dir), "--threads", str(threads), "--timeout", str(timeout)]
    procs: dict[str, subprocess.Popen] = {}

    def start(name: str, module: str, *extra: str) -> subprocess.Popen:
        log = open(run_dir / f"{name}.log", "w")
        procs[name] = subprocess.Popen([sys.executable, "-m", f"distributed.{module}", *common, *extra], cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
        log.close()
        return procs[name]

    try:
        server = start("server", "server", "--defence", defence, "--rounds", str(rounds), "--seed", str(seed), "--batch-size", str(batch_size),
                       *(["--chain", chain] if chain else []), *(["--ipfs"] if ipfs else []),
                       *(["--zk", "--zk-mode", zk_mode, *(["--zk-ratio", str(zk_ratio)] if zk_ratio is not None else [])] if zk else []), *(["--zk-chain"] if zk and zk_chain else []), *(["--zk-enforce", zk_enforce] if zk and zk_enforce != "off" else []),
                       *(["--zk-lie-about", ",".join(str(d) for d in zk_lie_about)] if zk and zk_lie_about else []), *(["--zk-receipts"] if zk and zk_receipts else []))
        port = _wait_for(run_dir / "server.port", server)
        ports = {d: port for d in DEVICE_IDS}
        if defence == "fog":
            fogs = {name: start(f"fog_{name}", "fog", "--fog", name, "--server-port", str(port), *(["--drop", ",".join(str(d) for d in fog_drop)] if fog_drop else [])) for name in FOG_GROUPS}
            fog_ports = {name: _wait_for(run_dir / f"fog_{name}.port", proc) for name, proc in fogs.items()}
            ports = {d: fog_ports[FOG_OF[d]] for d in DEVICE_IDS}
        for d in DEVICE_IDS:
            start(f"device_{d}", "device", "--device", str(d), "--data", str(data), "--port", str(ports[d]),
                  "--attack", attack if d in attackers else "none", "--misbehave", (misbehave or {}).get(d, ""), "--zk-slots", str(zk_slots), "--zk-prover", zk_prover)
        if server.wait(timeout=timeout * 2) != 0:
            raise RuntimeError("the server failed:\n" + (run_dir / "server.log").read_text()[-2000:])
        for name, proc in procs.items():
            proc.wait(timeout=60)
    finally:
        for proc in procs.values():
            if proc.poll() is None:
                proc.kill()
    return json.loads((run_dir / "outcome.json").read_text())


def _keys_for(outcome: dict, allow_test_keys: bool):
    from bcfl_ids import zk

    layout = zk.LAYOUTS[outcome["zk"].get("layout", "chunks")]
    return zk.audit_layout(layout, outcome["zk"].get("keys"), allow_test_keys)


def _fog_groups(outcome: dict):
    """A fog run as one smaller run per fog group: the group's records, its own step, bounds and reference, and its own contract."""
    for name in sorted(FOG_GROUPS):
        records = [r for r in outcome["records"] if FOG_OF[r["client"]] == name]
        rounds = [{"round": x["round"], **x["groups"][name]} for x in outcome["zk"]["rounds"] if name in x["groups"]]
        registry = (outcome["zk"]["registry"] or {}).get(name)
        yield {**outcome, "records": records, "zk": {**outcome["zk"], "rounds": rounds, "registry": registry}}


def _joined(parts: list[dict], outcome: dict) -> dict:
    out = {k: sum((p[k] for p in parts), [] if isinstance(parts[0][k], list) else 0) for k in parts[0] if k not in ("registry", "registry_gas")}
    if "registry" in parts[0]:
        out["registry"], out["registry_gas"] = outcome["zk"]["registry"], outcome["zk"]["gas"]
    return out


def audit_run(run_dir: Path, outcome: dict, allow_test_keys: bool = False) -> dict:
    """Everything an outsider can check: the records against the ledger, and every decision against the stored files."""
    published = {json.loads(f.read_text())["device"]: json.loads(f.read_text())["address"] for f in (run_dir / "published").glob("*.json")}
    config = outcome["config"]
    if outcome["chain"]:
        ledger = ChainLedger.attach(outcome["chain"]["address"], outcome["chain"]["rpc"])
        entries, models, scale, keys = ledger.entries, ledger.models, ledger.scale, ledger.device_keys
    else:
        saved = outcome["ledger"]
        entries, models, scale = saved["entries"], saved["models"], saved["scale"]
        keys = {int(k): v for k, v in saved["device_keys"].items()}
        scale = {"scale_hash": scale["scale_hash"], "stats": {int(k): v for k, v in scale["stats"].items()}}
    store = UpdateStore(run_dir / "store", IpfsClient(DEFAULT_IPFS_API))
    sizes = {int(k): v for k, v in outcome["sizes"].items()}
    mode = (outcome.get("zk") or {}).get("enforce", "off")
    excluded: set = set()
    if mode != "off":   # the zero-knowledge enforcement leaves out what the proofs do not admit; the audit derives the same set from the records
        from bcfl_ids import zk as zk_module

        excluded = {(r["round"], r["client"]) for r in outcome["records"] if not zk_module.admits(mode, r.get("zk"))[0]}
    result = recheck_run(config, entries, models, sizes, store, scale, keys, published, also_excluded=excluded)
    result["records_match_ledger"] = audit(outcome["records"], entries)["valid"]
    result["sent"] = audit_sent(run_dir, outcome, entries, published)
    for p in result["sent"]["dropped"]:
        result["problems"].append({"round": p["round"], "client": p["client"], "problem": "the device signed an update for this round that the ledger does not have: lost or thrown away on the way (fog node or server)"})
        result["valid"] = False
    if outcome.get("zk"):
        layout, key_set, key_problem = _keys_for(outcome, allow_test_keys)
        parts = list(_fog_groups(outcome)) if config["defence"] == "fog" else [outcome]
        result["zk"] = _joined([audit_zk(run_dir, part, store, ledger if outcome["chain"] else None, layout) for part in parts], outcome)
        result["zk"]["key_set"] = key_set
        if key_problem:
            result["zk"]["problems"].insert(0, {"round": 0, "client": 0, "problem": key_problem})
        if result["zk"]["problems"]:
            result["problems"] += [{"round": p["round"], "client": p["client"], "problem": "zero-knowledge: " + p["problem"]} for p in result["zk"]["problems"]]
            result["valid"] = False
    if outcome.get("zk"):
        result["zk"]["published"] = _joined([audit_published(run_dir, part, store, published, layout) for part in parts], outcome)
        for p in result["zk"]["published"]["problems"]:
            result["problems"].append({"round": p["round"], "client": p["client"], "problem": "zero-knowledge: " + p["problem"]})
            result["valid"] = False
        result["zk"]["rebuilt"] = rebuild_rounds(run_dir, outcome, store, result["zk"]["published"]["dropped"])
    if mode != "off":
        wrongly = [(r["round"], r["client"]) for r in outcome["records"] if (r["round"], r["client"]) in excluded and r["included"]]
        result["zk"]["enforce"], result["zk"]["excluded"] = mode, sorted(excluded)
        for rnd, client in wrongly:
            result["problems"].append({"round": rnd, "client": client, "problem": "zero-knowledge: aggregated although the proofs do not admit it"})
            result["valid"] = False
    return result


def audit_sent(run_dir: Path, outcome: dict, entries: list[dict], addresses: dict) -> dict:
    """The devices' own signed notes of the updates they sent, against the ledger. A missing entry for a note signed by the device was
    not the device's choice. A note cannot show when it was written: a device could write one afterwards to blame the server."""
    from bcfl_ids.signing import KIND_UPDATE, signed_by

    recorded = {(e["round"], e["client"]) for e in entries}
    seen, dropped = 0, []
    for path in sorted((run_dir / "published" / "updates").glob("*.json")):
        try:
            note = json.loads(path.read_text())
            rnd, device = int(note["round"]), int(note["device"])
            ok = signed_by(addresses[device], bytes.fromhex(note["signature"]), outcome.get("domain", ""), KIND_UPDATE, rnd, device, note["hash"])
        except (ValueError, KeyError, TypeError):
            continue
        if not ok:
            continue
        seen += 1
        if (rnd, device) not in recorded:
            dropped.append({"round": rnd, "client": device})
    return {"notes": seen, "dropped": dropped}


def audit_zk(run_dir: Path, outcome: dict, store, ledger, layout=None) -> dict:
    """What an outsider can check about the size proofs: they verify, they are for the update on the ledger, and the chain agrees."""
    import numpy as np

    from bcfl_ids import zk
    from bcfl_ids.storage import cid_from_hash

    if outcome["zk"].get("layout") == "align":
        return audit_align(outcome, store, ledger, layout)
    layout = layout or zk.LAYOUTS[outcome["zk"].get("layout", "chunks")]
    registry = zk.NormProofRegistry.attach(ledger, outcome["zk"]["registry"]) if ledger is not None and outcome["zk"]["registry"] else None
    problems, proofs, checked, unproven = [], [], [], []
    for rec in outcome["records"]:
        field = rec.get("zk")
        if not field or not field.get("proved"):
            unproven.append({"round": rec["round"], "client": rec["client"], "reason": (field or {}).get("reason", "no zk field")})
            continue
        for j, chunk in enumerate(field["chunks"]):
            data = json.loads(store.get(cid_from_hash(chunk["proof"])))
            proofs.append(data)
            checked.append((rec, j, chunk, data))
    verdicts = zk.verify(proofs, layout)
    by_update: dict = {}
    for (rec, j, chunk, data), ok in zip(checked, verdicts):
        where = {"round": rec["round"], "client": rec["client"]}
        if not ok:
            problems.append({**where, "problem": f"proof of chunk {j} does not verify"})
        if [str(x) for x in data["publicSignals"]] != [chunk["commitment"], chunk["bound2"]]:
            problems.append({**where, "problem": f"proof of chunk {j} is not for the commitment and bound in the record"})
        by_update.setdefault((rec["round"], rec["client"]), (rec, []))[1].append(chunk)
    # the commitments again, from the update the ledger holds (the auditor can read the stored update in this system)
    owed = []
    for (rec, chunks) in by_update.values():
        update = np.frombuffer(store.get(cid_from_hash(rec["update_hash"])), dtype=np.float32)
        owed += [((rec["round"], rec["client"], j), c) for j, c in enumerate(zk.quantise(update, rec["zk"]["step"], layout))]
    again = dict(zip([k for k, _ in owed], zk.commit([c for _, c in owed], layout))) if owed else {}
    for (rec, chunks) in by_update.values():
        # one proof for every chunk of the update, no fewer: otherwise a part of the update would be covered by nothing
        needed = sum(1 for key in again if key[:2] == (rec["round"], rec["client"]))
        if len(chunks) != needed:
            problems.append({"round": rec["round"], "client": rec["client"], "problem": f"the record proves {len(chunks)} chunks of an update that has {needed}"})
        for j, chunk in enumerate(chunks[:needed]):
            if again[(rec["round"], rec["client"], j)] != chunk["commitment"]:
                problems.append({"round": rec["round"], "client": rec["client"], "problem": f"the commitment of chunk {j} is not that of the update on the ledger"})
    if registry is not None:
        for (rnd, cl), (rec, chunks) in by_update.items():
            held = registry.read(rnd, cl)
            if held != [(c["commitment"], int(c["bound2"])) for c in chunks]:
                problems.append({"round": rnd, "client": cl, "problem": "the registry contract holds other commitments or bounds"})
    return {"chunks_verified": len(proofs), "updates_proved": len(by_update), "unproven": unproven, "registry": outcome["zk"]["registry"],
            "registry_gas": outcome["zk"]["gas"], "problems": problems}


def audit_published(run_dir: Path, outcome: dict, store, addresses: dict, layout=None) -> dict:
    """The devices' own copies of their signed proof submissions (taken from the devices, not from the server). For every update that the
    server's record says has no valid proof: if the device published a submission that is signed by it and checks out against the update
    on the ledger, the server's record is wrong (it dropped the proof, or the device published it afterwards: nothing here shows when)."""
    import numpy as np

    from bcfl_ids import zk
    from bcfl_ids.signing import KIND_PROOF, signed_by
    from bcfl_ids.storage import cid_from_hash

    layout = layout or zk.LAYOUTS[outcome["zk"].get("layout", "chunks")]
    rounds = {r["round"]: r for r in outcome["zk"]["rounds"]}
    domain = outcome.get("domain") or (outcome["chain"] or {}).get("address")
    problems, genuine, valid = [], 0, 0
    late, dropped = [], []
    chain = ChainLedger.attach(outcome["chain"]["address"], outcome["chain"]["rpc"]) if outcome["chain"] else None
    cache: dict = {}

    def round_numbers(rnd: int):
        if rnd not in cache:
            recs = [r for r in outcome["records"] if r["round"] == rnd]
            updates = {r["client"]: np.frombuffer(store.get(cid_from_hash(r["update_hash"])), dtype=np.float32) for r in recs}
            info = rounds[rnd]
            ref_chunks = zk.quantise(zk.reference(np.stack(list(updates.values()))), info["step"], layout) if layout.aligned else None
            cache[rnd] = (updates, ref_chunks)
        return cache[rnd]

    for rec in outcome["records"]:
        field = rec.get("zk")
        if field and field.get("proved"):
            continue
        path = run_dir / "published" / "proofs" / f"{rec['round']}_{rec['client']}.json"
        if not path.exists() or rec["client"] not in addresses or domain is None:
            continue
        sub = json.loads(path.read_text())
        proofs = sub["proofs"]
        try:
            if not signed_by(addresses[rec["client"]], bytes.fromhex(sub["signature"]), domain, KIND_PROOF, rec["round"], rec["client"], zk.submission_hash(proofs)):
                continue
        except ValueError:
            continue
        genuine += 1
        info = rounds[rec["round"]]
        updates, ref_chunks = round_numbers(rec["round"])
        q_chunks = zk.quantise(updates[rec["client"]], info["step"], layout)
        count = len(ref_chunks) if layout.aligned else len(info["bounds"])
        if len(proofs) != count or not all(isinstance(p, dict) and p.get("ok") and "proof" in p and "publicSignals" in p for p in proofs):
            continue   # it says it could not prove, or is not a full set: nothing to hold against the record
        good = all(zk.verify(proofs, layout))
        commits = zk.commit(q_chunks, layout)
        if layout.aligned:
            numbers = zk.align_numbers(q_chunks, ref_chunks)
            for j, p in enumerate(proofs):
                seen = zk.decode_align(p["publicSignals"])
                if (seen["commitment"], seen["ref_commitment"], seen["energy"], seen["ref_energy"], seen["dot"]) != (commits[j], info["reference"][j], numbers["energy"][j], numbers["ref_energy"][j], numbers["dot"][j]):
                    good = False
        else:
            good = good and all([str(x) for x in p["publicSignals"]] == [commits[j], str(info["bounds"][j])] for j, p in enumerate(proofs))
        if not good:
            continue
        # With receipts on the chain, whether the device had these proofs before the server recorded the round is a matter of block order.
        when = None
        address = sub.get("receipts") or outcome["zk"].get("receipts")
        if address and chain is not None:
            from bcfl_ids import receipts

            when = receipts.timing(chain.w3, address, chain, rec["round"], rec["client"], zk.submission_hash(proofs))
        if when in ("after", "absent"):
            late.append({"round": rec["round"], "client": rec["client"], "receipt": when})
            continue
        valid += 1
        admitted = {"proved": True}
        if layout.aligned:
            totals = [sum(numbers[k]) for k in ("energy", "ref_energy", "dot")]
            admitted["size_ok"], admitted["direction_ok"] = zk.align_verdict(*totals, info["bound"], *info["cos"])
        dropped.append({"round": rec["round"], "client": rec["client"], "admitted": zk.admits(outcome["zk"].get("enforce", "off"), admitted)[0]})
        timed = " and posted its receipt on the chain before the server recorded the round" if when == "before" else ""
        problems.append({"round": rec["round"], "client": rec["client"],
                         "problem": f"the record says '{(field or {}).get('reason', 'no zero-knowledge field')}', but the device published a signed submission whose proofs check out for this update{timed}"})
    return {"signed_submissions_seen": genuine, "valid_but_not_in_record": valid, "dropped": dropped, "late": late, "problems": problems}


def rebuild_rounds(run_dir: Path, outcome: dict, store, dropped: list[dict]) -> list[dict]:
    """Redo the aggregation of every round in which an update was wrongly left out, with it put back, from that round's recorded starting
    model. The corrected model is written to <run_dir>/corrected/. Later rounds cannot be redone this way: the devices trained from the
    model the server sent."""
    import numpy as np

    from bcfl_ids.defences import apply_round
    from bcfl_ids.model import initial_weights
    from bcfl_ids.simulator import update_bytes, weights_hash
    from bcfl_ids.storage import cid_from_hash

    config = outcome["config"]
    defence = DEFENCES[config["defence"]]

    def load(digest: str) -> torch.Tensor:
        return torch.from_numpy(np.frombuffer(store.get(cid_from_hash(digest)), dtype=np.float32).copy())

    models = ChainLedger.attach(outcome["chain"]["address"], outcome["chain"]["rpc"]).models if outcome["chain"] else outcome["ledger"]["models"]
    anchored = {m["round"]: m["model_hash"] for m in models}
    out = []
    for rnd in sorted({d["round"] for d in dropped if d["admitted"]}):
        back = {d["client"] for d in dropped if d["round"] == rnd and d["admitted"]}
        recs = [r for r in outcome["records"] if r["round"] == rnd]
        # put back only what the gate and probation would have let in
        restored = {r["client"] for r in recs if r["client"] in back and r["gate_passed"] and not r["on_probation"] and not r["included"]}
        if not restored:
            continue
        keep = [i for i, r in enumerate(recs) if r["included"] or r["client"] in restored]
        previous = load(anchored[rnd - 1]) if rnd > 1 else initial_weights(config["seed"])
        sizes = torch.tensor([float(outcome["sizes"][str(r["client"])]) for r in recs])
        model = apply_round(previous, torch.stack([load(r["update_hash"]) for r in recs]), keep, sizes, defence, config["trim"], config["krum_f"])
        (run_dir / "corrected").mkdir(exist_ok=True)
        (run_dir / "corrected" / f"round_{rnd}.bin").write_bytes(update_bytes(model))
        out.append({"round": rnd, "restored": sorted(restored), "model_hash": weights_hash(model), "largest_weight_change": float((model - load(anchored[rnd])).abs().max())})
    return out


def audit_align(outcome: dict, store, ledger, layout=None) -> dict:
    """The aligned layout, from outside: the proofs verify; the numbers in them are those of the update on the ledger against the round's
    reference, which is recomputed from the stored updates; the size and direction verdicts follow from the numbers; the contract agrees."""
    import numpy as np

    from bcfl_ids import zk
    from bcfl_ids.storage import cid_from_hash

    layout = layout or zk.ALIGN
    registry =zk.AlignRegistry.attach(ledger, outcome["zk"]["registry"]) if ledger is not None and outcome["zk"]["registry"] else None
    rounds = {r["round"]: r for r in outcome["zk"]["rounds"]}
    by_round: dict = {}
    for rec in outcome["records"]:
        by_round.setdefault(rec["round"], []).append(rec)
    problems, unproven, outside, verified, proved = [], [], [], 0, 0
    for rnd, recs in sorted(by_round.items()):
        info = rounds[rnd]
        step = info["step"]
        updates = {rec["client"]: np.frombuffer(store.get(cid_from_hash(rec["update_hash"])), dtype=np.float32) for rec in recs}
        stack = np.stack([updates[rec["client"]] for rec in recs])
        ref_chunks = zk.quantise(zk.reference(stack), step, layout)
        ref_commits = zk.commit(ref_chunks, layout)
        if ref_commits != info["reference"]:
            problems.append({"round": rnd, "client": 0, "problem": "the round's reference is not the median of the stored updates"})
        if zk.align_bound(stack, step, info["ratio"]) != info["bound"]:
            problems.append({"round": rnd, "client": 0, "problem": "the round's size bound is not the gate's rule applied to the stored updates"})
        bound, (cos_num, cos_den) = info["bound"], info["cos"]
        if registry is not None and registry.reference_of(rnd) != {"commitments": ref_commits, "bound2": bound, "cos": (cos_num, cos_den)}:
            problems.append({"round": rnd, "client": 0, "problem": "the registry holds another reference or bound than the stored updates give"})
        for rec in recs:
            where = {"round": rnd, "client": rec["client"]}
            field = rec.get("zk")
            if not field or not field.get("proved"):
                unproven.append({**where, "reason": (field or {}).get("reason", "no zk field")})
                continue
            proofs = [json.loads(store.get(cid_from_hash(c["proof"]))) for c in field["chunks"]]
            verdicts = zk.verify(proofs, layout)
            q_chunks = zk.quantise(updates[rec["client"]], step, layout)
            commits = zk.commit(q_chunks, layout)
            numbers = zk.align_numbers(q_chunks, ref_chunks)
            proved += 1
            if len(field["chunks"]) != len(commits):
                problems.append({**where, "problem": f"the record proves {len(field['chunks'])} chunks of an update that has {len(commits)}"})
            for j, (chunk, data, ok) in enumerate(zip(field["chunks"], proofs, verdicts)):
                verified += 1
                if not ok:
                    problems.append({**where, "problem": f"proof of chunk {j} does not verify"})
                seen = zk.decode_align(data["publicSignals"])
                if (seen["commitment"], seen["ref_commitment"], seen["energy"], seen["ref_energy"], seen["dot"]) != (commits[j], ref_commits[j], numbers["energy"][j], numbers["ref_energy"][j], numbers["dot"][j]):
                    problems.append({**where, "problem": f"proof of chunk {j} is not about the update on the ledger and the round's reference"})
                if chunk["commitment"] != commits[j] or chunk["ref_commitment"] != ref_commits[j]:
                    problems.append({**where, "problem": f"the record's commitments for chunk {j} are not those of the update on the ledger"})
            energy, ref_energy, dot = sum(numbers["energy"]), sum(numbers["ref_energy"]), sum(numbers["dot"])
            size_ok, direction_ok = zk.align_verdict(energy, ref_energy, dot, bound, cos_num, cos_den)
            if (field["energy"], field["ref_energy"], field["dot"], field["size_ok"], field["direction_ok"]) != (energy, ref_energy, dot, size_ok, direction_ok):
                problems.append({**where, "problem": "the record's numbers or verdicts are not those of the update on the ledger"})
            if not (size_ok and direction_ok):
                outside.append({**where, "size_ok": size_ok, "direction_ok": direction_ok, "cosine": round(dot / max(1e-12, (energy * ref_energy) ** 0.5), 3)})
            if registry is not None:
                held = registry.result_of(rnd, rec["client"])
                if (held["commitments"], held["energy"], held["ref_energy"], held["dot"], held["size_ok"], held["direction_ok"]) != (commits, energy, ref_energy, dot, size_ok, direction_ok):
                    problems.append({**where, "problem": "the registry contract holds other numbers or verdicts than the update on the ledger gives"})
    return {"chunks_verified": verified, "updates_proved": proved, "unproven": unproven, "outside_rules": outside, "registry": outcome["zk"]["registry"],
            "registry_gas": outcome["zk"]["gas"], "problems": problems}


def score(run_dir: Path, outcome: dict, data: Path, attackers=()) -> dict:
    """Evaluate the final model on the test rows. Neither the server nor a device ever holds all of these."""
    scale_hash = (outcome["ledger"] or {}).get("scale", {}).get("scale_hash") if not outcome["chain"] else ChainLedger.attach(outcome["chain"]["address"], outcome["chain"]["rpc"]).scale["scale_hash"]
    store = UpdateStore(run_dir / "store", IpfsClient(DEFAULT_IPFS_API))
    scale = scale_from_bytes(store.get(cid_from_hash(scale_hash)))
    model = Detector()
    load_flat(model, torch.from_numpy(np.frombuffer((run_dir / "final_weights.bin").read_bytes(), dtype=np.float32).copy()))
    with np.load(data) as arrays:
        clients = [ClientData(d, None, None, arrays[f"x_test_{d}"], arrays[f"y_test_{d}"]) for d in DEVICE_IDS]
    return summarise(evaluate_cube(model, clients, scale), list(attackers))


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, default=DEMO_DIR / "demo_data.npz")
    p.add_argument("--run-dir", type=Path, default=RUNTIME_DIR / "distributed")
    p.add_argument("--defence", choices=sorted(DEFENCES), default="proposed")
    p.add_argument("--rounds", type=int, default=5)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--attack", choices=DEVICE_ATTACKS, default="none")
    p.add_argument("--attackers", default="", help="device numbers, e.g. 1,4,7")
    p.add_argument("--chain", default="")
    p.add_argument("--ipfs", action="store_true")
    p.add_argument("--zk", action="store_true", help="devices prove their updates' size in zero knowledge (needs zk/scripts/build.ps1)")
    p.add_argument("--zk-chain", action="store_true", help="with --zk and --chain: a contract verifies the proofs too")
    p.add_argument("--zk-slots", type=int, default=2, help="with --zk: how many devices prove at once on this computer; 3 is somewhat faster and needs more free memory")
    p.add_argument("--zk-prover", choices=("snarkjs", "native"), default="snarkjs", help="with --zk: native = the faster rapidsnark prover in a container (needs Docker running and tools/rapidsnark)")
    p.add_argument("--zk-receipts", action="store_true", help="with --zk and --chain: devices post the hash of their proofs to the chain first")
    p.add_argument("--zk-ratio", type=float, default=None, help="default: the gate's norm ratio, squared")
    p.add_argument("--zk-enforce", choices=("off", "proof", "rules"), default="off", help="leave out of the aggregation an update with no valid proof (proof), or also one outside the size/direction rules (rules)")
    p.add_argument("--zk-mode", choices=("single", "chunks", "align"), default="single", help="single: one size proof per update; chunks: size proofs of 4,000 numbers each; align: chunk proofs of size AND direction against the round's reference")
    p.add_argument("--recheck", action="store_true", help="run nothing: audit the saved run in --run-dir again (a chain run needs that chain still running)")
    p.add_argument("--allow-test-keys", action="store_true", help="with --recheck: check proofs made with the old single-contributor test keys")
    args = p.parse_args()
    if args.recheck:
        outcome = json.loads((args.run_dir / "outcome.json").read_text())
        checked = audit_run(args.run_dir, outcome, args.allow_test_keys)
        z = checked.get("zk") or {}
        print(f"re-check valid: {checked['valid']} | records match the ledger: {checked['records_match_ledger']} | keys: {z.get('key_set', '-')} | chunk proofs verified: {z.get('chunks_verified', 0)}")
        for problem in checked["problems"][:5]:
            print("  problem:", problem)
        return
    attackers =[int(a) for a in args.attackers.split(",") if a]
    started = time.time()
    if args.zk and args.zk_prover == "native":
        from bcfl_ids import zk as zk_module

        if not zk_module.native_available():
            raise SystemExit("run: --zk-prover native needs Docker running, the image " + zk_module.native_image() + " and the prover in " + str(zk_module.RAPIDSNARK))
    outcome = launch(args.run_dir, args.data, args.defence, args.rounds, args.seed, attack=args.attack, attackers=attackers, chain=args.chain, ipfs=args.ipfs,
                      zk=args.zk, zk_chain=args.zk_chain, zk_ratio=args.zk_ratio, zk_mode=args.zk_mode, zk_enforce=args.zk_enforce, zk_receipts=args.zk_receipts, zk_slots=args.zk_slots, zk_prover=args.zk_prover, timeout=1800 if args.zk else 300)
    checked = audit_run(args.run_dir, outcome)
    final = score(args.run_dir, outcome, args.data, attackers)
    (args.run_dir / "audit.json").write_text(json.dumps(checked))
    rejected = sorted({r["client"] for r in outcome["records"] if not r["gate_passed"]})
    print(f"{args.rounds} rounds in {time.time() - started:.0f} s | macro F1 {final['macro_f1']:.3f} | devices with a rejected update: {rejected or 'none'}")
    print(f"records match the ledger: {checked['records_match_ledger']} | re-check valid: {checked['valid']} | scale: {checked['scale']} | "
          f"signatures: {checked['signatures']} | files: {checked['files_checked']} | stored on IPFS: {outcome['ipfs']['ipfs_files']}")
    sent = checked["sent"]
    print(f"devices' own notes of what they sent: {sent['notes']} | sent but not recorded: {[(d['round'], d['client']) for d in sent['dropped']] or 'none'}")
    if checked.get("zk"):
        z = checked["zk"]
        print(f"zero knowledge: {z['chunks_verified']} chunk proofs verified, {z['updates_proved']} updates proved, {len(z['unproven'])} unproven {[(u['round'], u['client']) for u in z['unproven']]}, registry gas {z['registry_gas']:,}")
        p = z["published"]
        print(f"  devices' own signed copies: {p['signed_submissions_seen']} checked where the record has no proof; dropped by the server {[(d['round'], d['client']) for d in p['dropped']]}, posted late {[(d['round'], d['client']) for d in p['late']]}")
        for r in z["rebuilt"]:
            print(f"  round {r['round']} rebuilt with devices {r['restored']} put back: largest weight change {r['largest_weight_change']:.3g}")
        if z.get("enforce", "off") != "off":
            print(f"  zero-knowledge enforcement ({z['enforce']}): left out of the aggregation {z['excluded']}")
        if "outside_rules" in z:
            print(f"  outside the gate's rules (proved, but the numbers show it): {[(u['round'], u['client'], 'size' if not u['size_ok'] else 'direction') for u in z['outside_rules']]}")
    for problem in checked["problems"][:5]:
        print("  problem:", problem)


if __name__ == "__main__":
    main()
