"""One fog node, as its own program: it relays for its three devices and gates their updates against each other.

It holds no key. It is assumed honest, as in the rest of the project; the re-check recomputes its verdicts from the
stored updates, so a fog node that reports other verdicts is caught.
"""
from __future__ import annotations

import argparse
import socket
from pathlib import Path

import numpy as np
import torch

from bcfl_ids.config import DEFENCES, FOG_GROUPS, SimConfig
from bcfl_ids.defences import gate_round
from bcfl_ids.ledger import sha256_hex
from bcfl_ids.signing import KIND_UPDATE, signed_by

from . import wire


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--fog", choices=sorted(FOG_GROUPS), required=True)
    p.add_argument("--server-port", type=int, required=True)
    p.add_argument("--run-dir", type=Path, required=True)
    p.add_argument("--threads", type=int, default=1)
    p.add_argument("--timeout", type=float, default=300)
    p.add_argument("--drop", default="", help="for tests only: devices (comma-separated) whose updates this fog node throws away")
    args = p.parse_args()
    torch.set_num_threads(args.threads)

    listener = socket.create_server(("127.0.0.1", 0))
    listener.settimeout(args.timeout)
    (args.run_dir / f"fog_{args.fog}.tmp").write_text(str(listener.getsockname()[1]))
    (args.run_dir / f"fog_{args.fog}.tmp").replace(args.run_dir / f"fog_{args.fog}.port")
    server = socket.create_connection(("127.0.0.1", args.server_port), timeout=args.timeout)
    wire.send(server, {"type": "fog", "fog": args.fog})

    links: dict[int, socket.socket] = {}
    addresses: dict[int, str] = {}
    hellos = {}
    while len(links) < len(FOG_GROUPS[args.fog]):
        sock, _ = listener.accept()
        sock.settimeout(args.timeout)
        header, _ = wire.recv(sock)
        device = header.get("device")
        if device not in FOG_GROUPS[args.fog] or device in links:
            sock.close()
            continue
        links[device], addresses[device], hellos[device] = sock, header["address"], header
    for device in sorted(links):
        wire.send(server, hellos[device])

    def tell_all(header: dict, payload: bytes = b"") -> None:
        for device in list(links):
            try:
                wire.send(links[device], header, payload)
            except wire.Closed:
                del links[device]

    welcome, _ = wire.recv(server)
    tell_all(welcome)
    domain, cfg = welcome["domain"], SimConfig(**welcome["config"])
    for device in sorted(links):
        header, payload = wire.recv(links[device])
        wire.send(server, header, payload)
    scale_header, scale = wire.recv(server)
    tell_all(scale_header, scale)

    while True:
        header, weights = wire.recv(server)
        tell_all(header, weights)
        if header.get("type") != "round":
            return
        updates, signatures = {}, {}
        for device in sorted(links):
            try:
                reply, data = wire.recv(links[device])
                signature = bytes.fromhex(reply["signature"])
                if len(data) != len(weights) or not signed_by(addresses[device], signature, domain, KIND_UPDATE, header["round"], device, sha256_hex(data)):
                    raise wire.Closed("update not properly signed")
            except (wire.Closed, KeyError, ValueError) as exc:
                print(f"fog {args.fog}: round {header['round']}: device {device} left out: {exc}", flush=True)
                links.pop(device).close()
                continue
            if str(device) in args.drop.split(","):
                continue
            updates[device], signatures[device] = data, reply["signature"]
        devices = sorted(updates)
        verdicts = []
        if devices:
            stack = torch.stack([torch.from_numpy(np.frombuffer(updates[d], dtype=np.float32).copy()) for d in devices])
            verdicts = gate_round(stack, devices, DEFENCES["fog"], cfg.cos_min, cfg.ratio_max)
        wire.send(server, {"type": "group", "devices": devices, "signatures": [signatures[d] for d in devices], "verdicts": [v.to_dict() for v in verdicts]},
                  b"".join(updates[d] for d in devices))
        if welcome.get("zk") and devices:
            relay_proofs(server, links, header["round"])


def relay_proofs(server: socket.socket, links: dict[int, socket.socket], round_no: int) -> None:
    """The zero-knowledge step: pass the server's bounds on to the devices and their signed proofs back. The fog node checks nothing
    here and cannot forge a proof submission; a dropped one shows against the device's own published copy."""
    first, payload = wire.recv(server)
    expect = first["expect"]
    messages = [(first, payload), *(wire.recv(server) for _ in expect[1:])]
    for header, data in messages:
        device = header["to"]
        if device in links:
            try:
                wire.send(links[device], header, data)
            except wire.Closed:
                links.pop(device).close()
    for device in expect:   # one answer each, in this order, so the server knows whose it is
        reply, data = {"type": "lost", "round": round_no}, b""
        if device in links:
            try:
                reply, data = wire.recv(links[device])
            except wire.Closed as exc:
                print(f"fog: round {round_no}: device {device} sent no proofs: {exc}", flush=True)
                links.pop(device).close()
        wire.send(server, reply, data)


if __name__ == "__main__":
    try:
        main()
    except wire.Closed as exc:
        raise SystemExit(f"fog: {exc}") from exc
