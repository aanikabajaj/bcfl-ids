"""Fast pcap reader (Ethernet / IPv4 / TCP-UDP) that can also follow a file while another process is still writing it.

Much faster than scapy for the sizes involved, and it produces the same `Pkt` records as live.pcapio.read_pcap (a test checks
that). Non-IPv4 frames use their MAC addresses as host identifiers, as in read_pcap.
"""
from __future__ import annotations

import struct
import time
from pathlib import Path

from .extractor import Pkt


def _mac(b: bytes) -> str:
    return ":".join("%02x" % x for x in b)


def parse_frame(ts: float, data: bytes) -> Pkt | None:
    if len(data) < 14:
        return None
    dmac, smac, eth = _mac(data[0:6]), _mac(data[6:12]), struct.unpack("!H", data[12:14])[0]
    sip, dip, sport, dport = smac, dmac, 0, 0
    if eth == 0x0806 and len(data) >= 42:                       # ARP: the protocol addresses, as live.pcapio.read_pcap does
        sip, dip = ".".join(str(x) for x in data[28:32]), ".".join(str(x) for x in data[38:42])
    elif eth == 0x86DD and len(data) >= 54:                     # IPv6
        import ipaddress

        sip, dip = ipaddress.IPv6Address(data[22:38]).compressed, ipaddress.IPv6Address(data[38:54]).compressed
        proto, l4 = data[20], 54
        if proto in (6, 17) and len(data) >= l4 + 4:
            sport, dport = struct.unpack("!HH", data[l4:l4 + 4])
    elif eth == 0x0800 and len(data) >= 34:
        ihl = (data[14] & 0x0F) * 4
        proto = data[23]
        sip, dip = ".".join(str(x) for x in data[26:30]), ".".join(str(x) for x in data[30:34])
        l4 = 14 + ihl
        if proto in (6, 17) and len(data) >= l4 + 4:
            sport, dport = struct.unpack("!HH", data[l4:l4 + 4])
    return Pkt(ts, float(len(data)), smac, dmac, sip, dip, sport, dport)


def read_pcap_fast(path: str | Path, follow: bool = False, idle_timeout: float = 5.0, poll: float = 0.05):
    """Yield Pkt in file order. With follow=True keep waiting for more data until the file has been idle for `idle_timeout` s."""
    with open(path, "rb") as f:
        head = f.read(24)
        while len(head) < 24:
            if not follow:
                return
            time.sleep(poll); f.seek(0); head = f.read(24)
        magic = struct.unpack("<I", head[:4])[0]
        if magic in (0xA1B2C3D4, 0xA1B23C4D):
            end, nano = "<", magic == 0xA1B23C4D
        else:
            end, nano = ">", struct.unpack(">I", head[:4])[0] == 0xA1B23C4D
        last_data = time.time()
        while True:
            pos = f.tell()
            rec = f.read(16)
            if len(rec) < 16:
                f.seek(pos)
            else:
                sec, frac, incl, _orig = struct.unpack(end + "IIII", rec)
                data = f.read(incl)
                if len(data) == incl:
                    last_data = time.time()
                    p = parse_frame(sec + frac / (1e9 if nano else 1e6), data)
                    if p is not None:
                        yield p
                    continue
                f.seek(pos)                                  # a half-written record: try again in a moment
            if not follow or time.time() - last_data > idle_timeout:
                return
            time.sleep(poll)
