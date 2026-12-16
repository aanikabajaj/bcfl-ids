"""Split a headers-only pcap (real_device.strip_capture's format, e.g. a baseline capture's headers.pcap) into
~N-second chunk_NNNNN.pcap files, matching what real_device/live_capture.ps1 would have produced, so an existing
finished capture can be replayed through live/real_engine.py's chunk-reading loop (the live dashboard's "real"
mode) without a live device connected.

    python -m real_device.split_pcap_chunks real_device/captures/<name>/headers.pcap real_device/captures/<new_name>/chunks [piece_seconds]

Used to replay a device's existing baseline capture for a federation test where the capture wasn't made with
live_capture.ps1 (no chunks/ folder) - see real_device/README.md.
"""
from __future__ import annotations

import struct
import sys
from pathlib import Path

GLOBAL_HEADER_LEN = 24
REC_HEADER_LEN = 16
MAGIC = 0xA1B2C3D4


def split(src: Path, out_dir: Path, piece_seconds: float = 10.0) -> int:
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(src, "rb") as f:
        head = f.read(GLOBAL_HEADER_LEN)
        if len(head) < GLOBAL_HEADER_LEN or struct.unpack("<I", head[:4])[0] != MAGIC:
            raise ValueError("not a little-endian microsecond pcap")
        records = []
        while True:
            rec = f.read(REC_HEADER_LEN)
            if len(rec) < REC_HEADER_LEN:
                break
            sec, usec, incl, _orig = struct.unpack("<IIII", rec)
            data = f.read(incl)
            if len(data) < incl:
                break
            records.append((sec + usec / 1e6, rec, data))
    if not records:
        raise ValueError("no records found")
    piece_idx, piece_start, buf = 1, records[0][0], []
    for t, rec, data in records:
        if t - piece_start >= piece_seconds and buf:
            _write_piece(out_dir, piece_idx, head, buf)
            piece_idx += 1
            buf = []
            piece_start = t
        buf.append((rec, data))
    if buf:
        _write_piece(out_dir, piece_idx, head, buf)
    return piece_idx


def _write_piece(out_dir: Path, idx: int, head: bytes, buf: list) -> None:
    path = out_dir / f"chunk_{idx:05d}.pcap"
    with open(path, "wb") as f:
        f.write(head)
        for rec, data in buf:
            f.write(rec)
            f.write(data)


if __name__ == "__main__":
    src = Path(sys.argv[1])
    out_dir = Path(sys.argv[2])
    piece_seconds = float(sys.argv[3]) if len(sys.argv) > 3 else 10.0
    count = split(src, out_dir, piece_seconds)
    print(f"wrote {count} pieces to {out_dir}")
