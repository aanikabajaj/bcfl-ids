"""Read the headers-only pcap written by real_device.strip_capture into the same `Pkt` records the live pipeline uses.

The size of each packet is its real length from the record, not the 66 bytes that were kept.
"""
from __future__ import annotations

import struct
from pathlib import Path

from live.pcaptail import parse_frame


def read_headers_pcap(path: str | Path):
    with open(path, "rb") as f:
        head = f.read(24)
        if len(head) < 24 or struct.unpack("<I", head[:4])[0] != 0xA1B2C3D4:
            raise ValueError("not a little-endian microsecond pcap")
        while True:
            rec = f.read(16)
            if len(rec) < 16:
                return
            sec, usec, incl, orig = struct.unpack("<IIII", rec)
            data = f.read(incl)
            if len(data) < incl:
                return
            p = parse_frame(sec + usec / 1e6, data)
            if p is not None:
                p.size = float(orig)
                yield p
