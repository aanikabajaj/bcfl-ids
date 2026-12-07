"""The server, as its own program: it sees statistics, updates and signatures, never traffic data or a device's key.

The round follows bcfl_ids.simulator.run_simulation step for step (a test checks that both give the same records and
models). A device whose update does not arrive, or is not signed with its key, is left out of that round and has no
verdict on the ledger, which the re-check then reports.
"""
from __future__ import annotations

import argparse
import json
import socket
from pathlib import Path

import numpy as np
import torch

from bcfl_ids.chain import ChainLedger
from bcfl_ids.config import DEFENCES, DEVICE_IDS, FOG_GROUPS, FOG_OF, REP_PROBATION, SimConfig
from bcfl_ids.defences import GateVerdict, apply_round, gate_round, is_included
from bcfl_ids.ledger import InMemoryLedger, canonical_hash, sha256_hex
from bcfl_ids.model import initial_weights
from bcfl_ids.scaler import aggregate_pooled, aggregate_robust, scale_bytes, stats_from_bytes
from bcfl_ids.signing import KIND_UPDATE, signed_by
from bcfl_ids.simulator import update_bytes, weights_hash
from bcfl_ids.storage import DEFAULT_IPFS_API, IpfsClient, UpdateStore

from bcfl_ids import zk

from . import wire, zkphase


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--run-dir", type=Path, required=True)
    p.add_argument("--defence", choices=sorted(DEFENCES), default="proposed", help="fog needs fog nodes (distributed.fog); the others talk to the devices directly, and fedavg/median/trimmed/multikrum have no gate")
    p.add_argument("--rounds", type=int, default=5)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--chain", default="", help="RPC address of a local chain; without it the ledger is kept in memory")
    p.add_argument("--ipfs", action="store_true")
    p.add_argument("--zk", action="store_true", help="devices prove that their update is within a size bound (needs bcfl_ids/zk.py's tools; see --zk-mode)")
    p.add_argument("--zk-enforce", choices=zk.ENFORCE_MODES, default="off", help="with --zk: proof = an update with no valid proof is left out of the aggregation; rules = also one whose proved numbers break the size or direction rule (align mode); default off: proofs are evidence only")
    p.add_argument("--zk-chain", action="store_true", help="with --zk and --chain: the proofs are also verified by a contract")
    p.add_argument("--zk-ratio", type=float, default=None, help="a proof's bound is this many times the median device's squared length; default: the gate's own norm ratio, squared (so a device the gate accepts on size is also proved)")
    p.add_argument("--zk-mode", choices=sorted(zk.LAYOUTS), default="single", help="single: one size proof per update (326 MB key); chunks: size proofs of 4,000 numbers each; align: chunk proofs of size and direction against the round's reference")
    p.add_argument("--zk-receipts", action="store_true", help="with --zk and --chain: each device posts the hash of its proofs to the chain before handing them in, so an auditor can tell when it had them")
    p.add_argument("--zk-lie-about", default="", help="for tests only: the server claims that these devices (comma-separated) handed in no proofs")
    p.add_argument("--threads", type=int, default=1)
    p.add_argument("--timeout", type=float, default=300)
    args = p.parse_args()
    torch.set_num_threads(args.threads)
    cfg = SimConfig(defence=args.defence, rounds=args.rounds, seed=args.seed, batch_size=args.batch_size)
    if args.zk_enforce != "off" and not args.zk:
        raise SystemExit("server: --zk-enforce needs --zk")
    if args.zk and not zk.available(zk.LAYOUTS[args.zk_mode]):
        raise SystemExit("server: the zero-knowledge tools are not built (zk/scripts/build.ps1)")
    defence = DEFENCES[cfg.defence]

    listener = socket.create_server(("127.0.0.1", 0))
    listener.settimeout(args.timeout)
    (args.run_dir / "server.tmp").write_text(str(listener.getsockname()[1]))
    (args.run_dir / "server.tmp").replace(args.run_dir / "server.port")

    def accept() -> tuple[socket.socket, dict]:
        sock, _ = listener.accept()
        sock.settimeout(args.timeout)
        return sock, wire.recv(sock)[0]

    hellos: dict[int, dict] = {}
    links: dict[object, socket.socket] = {}  # device -> socket, or fog name -> socket
    if defence.fog:
        while len(links) < len(FOG_GROUPS):
            sock, header = accept()
            links[header["fog"]] = sock
        for name in sorted(links):
            for _ in FOG_GROUPS[name]:
                header, _ = wire.recv(links[name])
                hellos[header["device"]] = header
    else:
        while len(links) < len(DEVICE_IDS):
            sock, header = accept()
            device = header.get("device")
            if device not in DEVICE_IDS or device in links:
                sock.close()
                continue
            links[device], hellos[device] = sock, header
    devices = sorted(hellos)
    addresses = {d: hellos[d]["address"] for d in devices}

    ledger = ChainLedger(args.chain) if args.chain else InMemoryLedger()
    for d in devices:
        ledger.register(d, addresses[d])
    store = UpdateStore(args.run_dir / "store", IpfsClient(DEFAULT_IPFS_API) if args.ipfs else None)

    def tell_all(header: dict, payload: bytes = b"") -> None:
        for name in list(links):
            try:
                wire.send(links[name], header, payload)
            except wire.Closed:
                del links[name]

    # With fog nodes, every group has its own step, bounds and reference, as its gate does, and so its own copy of the contract.
    registries = {}
    if args.zk and args.zk_chain:
        kind = zk.AlignRegistry if zk.LAYOUTS[args.zk_mode].aligned else zk.NormProofRegistry
        registries = {g: kind(ledger, zk.LAYOUTS[args.zk_mode]) for g in (sorted(FOG_GROUPS) if defence.fog else [""])}
    receipts_at = None
    if args.zk and args.zk_receipts:
        if not args.chain:
            raise SystemExit("server: --zk-receipts needs --chain")
        from bcfl_ids import receipts

        receipts_at = {"address": receipts.deploy(ledger), "rpc": args.chain}
    tell_all({"type": "welcome", "domain": ledger.domain, "config": cfg.to_dict(), "zk": args.zk_mode if args.zk else False, "receipts": receipts_at})

    liars = {int(x) for x in args.zk_lie_about.split(",") if x.strip()}
    stats_data, signatures = {}, {}
    if defence.fog:
        for name in sorted(links):
            for _ in FOG_GROUPS[name]:
                header, data = wire.recv(links[name])
                stats_data[header["device"]], signatures[header["device"]] = data, bytes.fromhex(header["signature"])
    else:
        for d in devices:
            header, stats_data[d] = wire.recv(links[d])
            signatures[d] = bytes.fromhex(header["signature"])
    stats = [stats_from_bytes(stats_data[d]) for d in devices]
    scale = aggregate_robust(stats, cfg.trim) if defence.robust_scaler else aggregate_pooled(stats)
    for data in (*(stats_data[d] for d in devices), scale_bytes(scale)):
        store.put(data)
    ledger.anchor_scale({d: sha256_hex(stats_data[d]) for d in devices}, sha256_hex(scale_bytes(scale)), signatures)  # the ledger checks each signature
    tell_all({"type": "scale"}, scale_bytes(scale))

    w = initial_weights(cfg.seed)
    records: list[dict] = []
    left_out: list[dict] = []
    zk_rounds: list[dict] = []
    for round_no in range(1, cfg.rounds + 1):
        tell_all({"type": "round", "round": round_no}, update_bytes(w))
        updates: dict[int, bytes] = {}
        signed: dict[int, bytes] = {}
        fog_verdicts: dict[int, GateVerdict] = {}
        for name in sorted(links):
            try:
                header, data = wire.recv(links[name])
                if defence.fog:
                    size = w.numel() * 4
                    if len(data) != size * len(header["devices"]):
                        raise wire.Closed("group of the wrong length")
                    for i, d in enumerate(header["devices"]):
                        if d not in FOG_GROUPS[name]:
                            raise wire.Closed("a fog node reported a device that is not its own")
                        updates[d], signed[d] = data[i * size : (i + 1) * size], bytes.fromhex(header["signatures"][i])
                        fog_verdicts[d] = GateVerdict(**header["verdicts"][i])
                else:
                    updates[name], signed[name] = data, bytes.fromhex(header["signature"])
            except (wire.Closed, KeyError, ValueError, TypeError) as exc:
                print(f"server: round {round_no}: {name} lost: {exc}", flush=True)
                links.pop(name).close()
        for d in list(updates):
            if len(updates[d]) != w.numel() * 4 or not signed_by(addresses[d], signed[d], ledger.domain, KIND_UPDATE, round_no, d, sha256_hex(updates[d])):
                print(f"server: round {round_no}: device {d} left out: update not properly signed", flush=True)
                del updates[d]
                if d in links:
                    links.pop(d).close()
        present = sorted(updates)
        left_out += [{"round": round_no, "device": d} for d in devices if d not in updates]
        if not present:
            raise SystemExit("server: no update arrived")
        stack = torch.stack([torch.from_numpy(np.frombuffer(updates[d], dtype=np.float32).copy()) for d in present])
        verdicts = [fog_verdicts[d] for d in present] if defence.fog else gate_round(stack, present, defence, cfg.cos_min, cfg.ratio_max)
        proofs: dict[int, dict] = {}
        if args.zk:
            zk_ratio = args.zk_ratio if args.zk_ratio is not None else cfg.ratio_max ** 2

            def zk_step(talk: dict, members: list[int], rows: np.ndarray, registry):
                if zk.LAYOUTS[args.zk_mode].aligned:
                    return zkphase.run_align(talk, members, rows, round_no, zk_ratio, cfg.cos_min, store, registry, (ledger.domain, addresses), liars, defence.fog)
                return zkphase.run(talk, members, rows, round_no, zk_ratio, store, registry, zk.LAYOUTS[args.zk_mode], (ledger.domain, addresses), liars, defence.fog)

            if defence.fog:
                by_group = {}
                for name in sorted(FOG_GROUPS):
                    members = [d for d in present if FOG_OF[d] == name]
                    if members:
                        talk = {d: links[name] for d in members if name in links}
                        fields, by_group[name] = zk_step(talk, members, stack.numpy()[[present.index(d) for d in members]], registries.get(name))
                        proofs.update(fields)
                zk_rounds.append({"round": round_no, "groups": by_group})
                proved, there = (sum(t[k] for t in by_group.values()) for k in ("devices_proved", "devices_present"))
            else:
                proofs, totals = zk_step(links, present, stack.numpy(), registries.get(""))
                zk_rounds.append({"round": round_no, **totals})
                proved, there = totals["devices_proved"], totals["devices_present"]
            print(f"server: round {round_no}: {proved} of {there} updates proved within the bounds", flush=True)

        keep = []
        for i, d in enumerate(present):
            v = verdicts[i]
            rep_before = ledger.reputation(d)
            on_probation = defence.reputation and rep_before < REP_PROBATION
            included = is_included(v, defence, rep_before)
            kept_out = ""
            if args.zk and args.zk_enforce != "off":
                admitted, why = zk.admits(args.zk_enforce, proofs[d])
                if included and not admitted:
                    included, kept_out = False, why
            record = {
                "round": round_no, "client": d, "fog": FOG_OF[d] if defence.fog else None, "cosine": v.cosine, "norm_ratio": v.norm_ratio,
                "score": v.score, "gate_passed": v.passed, "on_probation": on_probation, "included": included,
                "reason": v.reason if not on_probation or not v.passed else "passed the gate, but on probation",
                "update_hash": weights_hash(stack[i]),
            }
            if kept_out:
                record["reason"] += f"; left out by the zero-knowledge enforcement: {kept_out}"
            if args.zk:
                record["zk"] = proofs[d]
            record_hash = canonical_hash(record)
            store.put(updates[d])
            entry = ledger.submit(round_no, d, v.score, record["update_hash"], record_hash, signed[d])
            records.append({**record, "record_hash": record_hash, "rep_before": entry["rep_before"], "rep_after": entry["rep_after"]})
            if included:
                keep.append(i)
        sizes = torch.tensor([float(hellos[d]["rows"]) for d in present])
        w = apply_round(w, stack, keep, sizes, defence, cfg.trim, cfg.krum_f)
        store.put(update_bytes(w))
        ledger.anchor_model(round_no, weights_hash(w))
        print(f"server: round {round_no}: {len(present)} updates, {len(keep)} used", flush=True)
    tell_all({"type": "done"})

    chain = {"address": ledger.address, "rpc": args.chain} if args.chain else None
    outcome = {
        "config": cfg.to_dict(), "sizes": {d: hellos[d]["rows"] for d in devices}, "records": records, "left_out": left_out, "chain": chain,
        # Kept for the in-memory ledger only. With a chain, the auditor reads the contract itself.
        "ledger": None if chain else {"entries": ledger.entries, "models": ledger.models, "scale": ledger.scale, "device_keys": ledger.device_keys},
        "ipfs": store.status(),
        "domain": ledger.domain, "zk": {"rounds": zk_rounds, "registry": ({g: r.address for g, r in registries.items()} if defence.fog else registries[""].address) if registries else None, "gas": sum(r.gas for r in registries.values()), "layout": args.zk_mode, "enforce": args.zk_enforce, "keys": zk.key_id(zk.LAYOUTS[args.zk_mode].verify_key), "receipts": receipts_at["address"] if receipts_at else None} if args.zk else None,
    }
    (args.run_dir / "outcome.json").write_text(json.dumps(outcome))
    (args.run_dir / "final_weights.bin").write_bytes(update_bytes(w))


if __name__ == "__main__":
    main()
