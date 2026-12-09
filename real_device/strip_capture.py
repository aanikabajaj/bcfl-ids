"""Turn a pktmon capture (pcapng, or an earlier headers pcap) into a small headers-only Ethernet pcap that keeps each packet's real size.

    python -m real_device.strip_capture real_device/captures/test1/raw.pcapng real_device/captures/test1/headers.pcap

Only the first 66 bytes of each packet (Ethernet, IP and TCP/UDP headers) are written, but the record keeps the packet's real length,
which `real_device.pcaplite.read_headers_pcap` reads back. No picture data survives.

pktmon records the Wi-Fi card's raw 802.11 data frames (header, then an LLC/SNAP tag, then the IP packet) and records each packet twice.
This script rewrites each frame as an Ethernet frame (so the rest of the pipeline reads it unchanged) and drops the second copy.
Prints a short summary so a capture can be checked.
"""
from __future__ import annotations

import struct
import sys
from collections import Counter
from pathlib import Path

KEEP = 66
DUP_WINDOW = 0.005                                      # seconds: an identical header seen again this soon is the second copy


def read_pcapng(path: Path):
    """Yield (epoch_seconds, captured_bytes, original_length) for every packet block."""
    ifaces: list[float] = []                              # ticks per second
    with open(path, "rb") as f:
        while True:
            head = f.read(8)
            if len(head) < 8:
                return
            btype, blen = struct.unpack("<II", head)
            body = f.read(blen - 8)
            if len(body) < blen - 8:
                return
            if btype == 1:                                # interface description
                res, pos = 1e6, 8
                while pos + 4 <= len(body) - 4:
                    code, ln = struct.unpack("<HH", body[pos:pos + 4])
                    if code == 0:
                        break
                    if code == 9 and ln >= 1:
                        v = body[pos + 4]
                        res = float(2 ** (v & 0x7F)) if v & 0x80 else 10.0 ** (v & 0x7F)
                    pos += 4 + ((ln + 3) // 4) * 4
                ifaces.append(res)
            elif btype == 6:                              # enhanced packet
                ifid, th, tl, cap, orig = struct.unpack("<IIIII", body[:20])
                res = ifaces[ifid] if ifid < len(ifaces) else 1e6
                yield ((th << 32 | tl) / res, body[20:20 + cap], orig)


def read_classic(path: Path):
    with open(path, "rb") as f:
        f.read(24)
        while True:
            rec = f.read(16)
            if len(rec) < 16:
                return
            sec, usec, incl, orig = struct.unpack("<IIII", rec)
            data = f.read(incl)
            if len(data) < incl:
                return
            yield sec + usec / 1e6, data, orig


def read_any(path: Path):
    with open(path, "rb") as f:
        magic = f.read(4)
    return read_classic(path) if magic == b"\xd4\xc3\xb2\xa1" else read_pcapng(path)


def to_ethernet(data: bytes, orig: int):
    """If `data` is an 802.11 data frame carrying IP/ARP, return (ethernet_frame_start, ethernet_length); if it already looks like
    Ethernet return it unchanged; otherwise None (management and control frames are dropped)."""
    if len(data) < 14:
        return None
    fc0, fc1 = data[0], data[1]
    if fc0 & 0x0C == 0x08:                                # an 802.11 data frame
        hdr = 24 + (2 if fc0 & 0x80 else 0)               # QoS data frames carry two more bytes
        to_ds, from_ds = fc1 & 1, (fc1 >> 1) & 1
        a1, a2, a3 = data[4:10], data[10:16], data[16:22]
        if to_ds and from_ds:
            hdr += 6; dst, src = a3, data[24:30]
        elif to_ds:
            dst, src = a3, a2
        elif from_ds:
            dst, src = a1, a3
        else:
            dst, src = a1, a2
        if fc1 & 0x80:
            hdr += 4                                      # HT control field
        if len(data) >= hdr + 8 and data[hdr:hdr + 6] == b"\xaa\xaa\x03\x00\x00\x00":
            ether = data[hdr + 6:hdr + 8]
            return bytes(dst) + bytes(src) + ether + data[hdr + 8:], orig - hdr - 8 + 14
        return None
    return data, orig                                     # already Ethernet


def main() -> None:
    src, dst = Path(sys.argv[1]), Path(sys.argv[2])
    n = total = dropped_other = dropped_dup = 0
    t0 = t1 = None
    peers: Counter = Counter()
    seen: dict[bytes, float] = {}
    with open(dst, "wb") as out:
        out.write(struct.pack("<IHHiIII", 0xA1B2C3D4, 2, 4, 0, 0, KEEP, 1))
        for ts, data, orig in read_any(src):
            conv = to_ethernet(data, orig)
            if conv is None:
                dropped_other += 1
                continue
            frame, wire = conv
            keep = frame[:KEEP]
            if ts - seen.get(keep, -1.0) < DUP_WINDOW:    # the second copy of the same packet
                dropped_dup += 1
                continue
            seen[keep] = ts
            if len(seen) > 20000:
                seen = {k: v for k, v in seen.items() if ts - v < DUP_WINDOW}
            sec = int(ts)
            out.write(struct.pack("<IIII", sec, int((ts - sec) * 1e6), len(keep), wire))
            out.write(keep)
            n += 1; total += wire
            t0 = ts if t0 is None else t0; t1 = ts
            if len(keep) >= 38 and keep[12:14] == b"\x08\x00":
                peers[(".".join(map(str, keep[26:30])), ".".join(map(str, keep[30:34])), int.from_bytes(keep[34:36], "big") if keep[23] in (6, 17) else 0,
                       int.from_bytes(keep[36:38], "big") if keep[23] in (6, 17) else 0)] += 1
    dur = (t1 - t0) if n > 1 else 0.0
    print(f"{n} packets kept ({dropped_dup} second copies and {dropped_other} non-data frames dropped), {total / 1e6:.1f} MB on the wire, {dur:.1f} s, {n / dur if dur else 0:.0f} packets/s")
    for (a, b, sp, dp), c in peers.most_common(6):
        print(f"  {a}:{sp} -> {b}:{dp}  {c}")


if __name__ == "__main__":
    main()
