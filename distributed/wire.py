"""Messages between the programs: a JSON header and a block of raw bytes, each with its length in front.

Nothing is ever unpickled, so a participant that sends rubbish can at worst cause an error. The links are plain TCP:
they are meant for one computer or an isolated network, and neither hide nor authenticate what passes. What a device
sends is authenticated by its signature, not by the link.
"""
from __future__ import annotations

import json
import socket
import struct

MAX_HEADER = 1 << 16
MAX_PAYLOAD = 1 << 26


class Closed(Exception):
    """The other side hung up, took too long, or sent something that is not a message."""


def send(sock: socket.socket, header: dict, payload: bytes = b"") -> None:
    head = json.dumps(header).encode()
    try:
        sock.sendall(struct.pack(">II", len(head), len(payload)) + head + payload)
    except OSError as exc:
        raise Closed(str(exc)) from exc


def _exactly(sock: socket.socket, n: int) -> bytes:
    parts, left = [], n
    while left:
        try:
            part = sock.recv(min(left, 1 << 20))
        except OSError as exc:
            raise Closed(str(exc)) from exc
        if not part:
            raise Closed("connection closed")
        parts.append(part)
        left -= len(part)
    return b"".join(parts)


def recv(sock: socket.socket) -> tuple[dict, bytes]:
    head_size, size = struct.unpack(">II", _exactly(sock, 8))
    if head_size > MAX_HEADER or size > MAX_PAYLOAD:
        raise Closed("message too large")
    try:
        header = json.loads(_exactly(sock, head_size))
    except ValueError as exc:
        raise Closed("unreadable header") from exc
    if not isinstance(header, dict):
        raise Closed("unreadable header")
    return header, _exactly(sock, size)
