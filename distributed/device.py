"""One device, as its own program. It reads only its own rows, makes its own key, and signs only what it computed itself.

Run by distributed.run. `--attack` makes this device malicious (only attacks a single device can carry out alone);
`--misbehave` is for testing how the others cope.
"""
from __future__ import annotations

import argparse
import json
import socket
from pathlib import Path

import numpy as np
import torch

from bcfl_ids import attacks as atk
from bcfl_ids.config import SimConfig
from bcfl_ids.ledger import sha256_hex
from bcfl_ids.model import Detector
from bcfl_ids.scaler import client_stats, poison_stats, scale_from_bytes, stats_bytes
from bcfl_ids.signing import KIND_PROOF, KIND_STATS, KIND_UPDATE, DeviceKey
from bcfl_ids.simulator import local_train, update_bytes

from . import wire

# random_weights shares one random generator between attackers in the simulator, and the crafted attacks need to see every
# honest update, so neither can be done by a device on its own.
DEVICE_ATTACKS = ("none", "label_flip", "sign_flip", "scaling", "targeted_evasion", "scaler_poison")


def prove_for_server(sock, update, round_no: int, me: int, args, layout_name: str = "chunks", key=None, domain: str = "", receipts: dict | None = None):
    """Prove, for the update just sent (whole, or chunk by chunk, as the server's welcome said), that it is within the bound it announces."""
    from bcfl_ids import zk

    from .slots import slot

    header, reference = wire.recv(sock)
    if header.get("type") != "zkbounds" or header.get("round") != round_no:
        raise SystemExit(f"device {me}: expected the bounds for round {round_no}")
    layout = zk.LAYOUTS[layout_name]
    chunks = zk.quantise(update, float(header["step"]), layout)   # the step is the server's: a device cannot pick one that shrinks its numbers
    with slot(args.run_dir, args.zk_slots):
        if layout.aligned:   # the server's reference (coordinate median of the updates) as 16-bit integers, in chunks
            m_chunks = np.frombuffer(reference, dtype=np.int16).reshape(int(header["chunks"]), zk.CHUNK).astype(np.int64).tolist()
            results = zk.prove_align(chunks, m_chunks, layout, args.zk_prover)
        else:
            results = zk.prove(chunks, [int(b) for b in header["bounds"]], layout, args.zk_prover)
    if args.misbehave == "bad-proof":   # claims another bound, or (aligned) a smaller size, than it was proved for
        for r in results:
            if r.get("ok"):
                if layout.aligned:
                    r["publicSignals"][2] = str(int(r["publicSignals"][2]) // 3)
                else:
                    r["publicSignals"][1] = str(int(r["publicSignals"][1]) * 3)
    # The submission is signed and also published by the device itself, so the server cannot make a proof disappear by saying that none
    # arrived: whoever audits the run takes the devices' own copies (the same way as their addresses) and checks them against the update.
    signature = key.sign(domain, KIND_PROOF, round_no, me, zk.submission_hash(results))
    out = args.run_dir / "published" / "proofs"
    out.mkdir(parents=True, exist_ok=True)
    copy = {"device": me, "round": round_no, "proofs": results, "signature": signature.hex()}
    late = args.misbehave == "late-receipt"   # for tests: the device keeps its proofs to itself and posts the receipt only afterwards
    if receipts and not late:   # on the chain before the server sees the proofs, so it can record nothing about them that predates this
        from bcfl_ids import receipts as chain_receipts

        chain_receipts.post(receipts["rpc"], receipts["address"], domain, round_no, me, zk.submission_hash(results), signature)
        copy["receipts"] = receipts["address"]
    (out / f"{round_no}_{me}.json").write_text(json.dumps(copy))
    if late:
        wire.send(sock, {"type": "zkproof", "device": me, "round": round_no, "proofs": []})
        return (receipts, domain, round_no, zk.submission_hash(results), signature, out / f"{round_no}_{me}.json")
    wire.send(sock, {"type": "zkproof", "device": me, "round": round_no, "proofs": results, "signature": signature.hex()})


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--device", type=int, required=True)
    p.add_argument("--data", type=Path, required=True, help="a .npz holding x_train_<device> and y_train_<device>")
    p.add_argument("--port", type=int, required=True, help="where its fog node, or the server, listens")
    p.add_argument("--run-dir", type=Path, required=True)
    p.add_argument("--attack", choices=DEVICE_ATTACKS, default="none")
    p.add_argument("--misbehave", default="", help="bad-signature, bad-proof, or leave-after-<round>")
    p.add_argument("--zk-slots", type=int, default=2, help="how many devices may prove at once on this computer (each proof needs about 2 GB)")
    p.add_argument("--zk-prover", choices=("snarkjs", "native"), default="snarkjs")
    p.add_argument("--threads", type=int, default=1)
    p.add_argument("--timeout", type=float, default=300)
    args = p.parse_args()
    torch.set_num_threads(args.threads)
    me = args.device

    with np.load(args.data) as data:  # only this device's arrays are read
        x, y = np.asarray(data[f"x_train_{me}"]), np.asarray(data[f"y_train_{me}"]).astype(np.int64)
    key = DeviceKey()  # made here; the private part never leaves this program
    published = args.run_dir / "published"
    published.mkdir(parents=True, exist_ok=True)
    (published / f"{me}.json").write_text(json.dumps({"device": me, "address": key.address}))  # what an auditor trusts

    sock = socket.create_connection(("127.0.0.1", args.port), timeout=args.timeout)
    wire.send(sock, {"type": "hello", "device": me, "address": key.address, "rows": len(y)})
    welcome, _ = wire.recv(sock)
    domain, cfg = welcome["domain"], SimConfig(**welcome["config"])

    stats = client_stats(x)
    if args.attack == "scaler_poison":
        stats = poison_stats(stats)
    data_bytes = stats_bytes(stats)
    wire.send(sock, {"type": "stats", "device": me, "signature": key.sign(domain, KIND_STATS, 0, me, sha256_hex(data_bytes)).hex()}, data_bytes)

    _, scale_data = wire.recv(sock)
    train_x = torch.from_numpy(scale_from_bytes(scale_data).apply(x))
    train_y = torch.from_numpy(y)
    if args.attack in atk.DATA_ATTACKS:
        train_y = atk.poison_labels(train_y, args.attack)
    torch.manual_seed(cfg.seed)
    model = Detector()
    signed_round = 0
    owed = None   # only for the late-receipt test: a receipt to post after the server has recorded the round

    while True:
        header, payload = wire.recv(sock)
        if owed:   # the next message from the server means the last round is on the ledger
            from bcfl_ids import receipts as chain_receipts

            posted_to, ledger_at, rnd, digest, sig, path = owed
            chain_receipts.post(posted_to["rpc"], posted_to["address"], ledger_at, rnd, me, digest, sig)
            path.write_text(json.dumps(json.loads(path.read_text()) | {"receipts": posted_to["address"]}))
            owed = None
        if header.get("type") != "round":
            return
        round_no = int(header["round"])
        if round_no <= signed_round:  # never sign twice for one round, whatever the server asks
            raise SystemExit(f"device {me}: asked again for round {round_no}")
        w = torch.from_numpy(np.frombuffer(payload, dtype=np.float32).copy())
        generator = torch.Generator().manual_seed(cfg.seed * 1000 + round_no * 10 + me)
        update = local_train(model, w, train_x, train_y, cfg, generator)
        if args.attack != "none":
            update = atk.post_train_update(args.attack, update, w, torch.Generator().manual_seed(cfg.seed * 7919 + round_no))
        data_bytes = update_bytes(update)
        signature = key.sign(domain, KIND_UPDATE, round_no, me, sha256_hex(data_bytes))
        signed_round = round_no
        if args.misbehave == "bad-signature":
            signature = DeviceKey().sign(domain, KIND_UPDATE, round_no, me, sha256_hex(data_bytes))
        # The device's own note of what it signed, kept where no fog node or server writes: an auditor can tell an update that was dropped
        # on the way from one that was never sent.
        (published / "updates").mkdir(exist_ok=True)
        (published / "updates" / f"{round_no}_{me}.json").write_text(json.dumps({"device": me, "round": round_no, "hash": sha256_hex(data_bytes), "signature": signature.hex()}))
        wire.send(sock, {"type": "update", "device": me, "round": round_no, "signature": signature.hex()}, data_bytes)
        if welcome.get("zk"):
            owed = prove_for_server(sock, update.numpy(), round_no, me, args, welcome["zk"] if isinstance(welcome["zk"], str) else "chunks", key, domain, welcome.get("receipts"))
        if args.misbehave == f"leave-after-{round_no}":
            return


if __name__ == "__main__":
    try:
        main()
    except wire.Closed as exc:
        raise SystemExit(f"device: {exc}") from exc
