"""Read packet files into extractor input, and generate small synthetic lab captures. Needs scapy (requirements-live.txt).

The generator makes ordinary-looking device traffic plus scripted attacks between made-up addresses in a
private range, written to a file. It sends nothing on any network.
"""
from __future__ import annotations

import random
from pathlib import Path

from .extractor import Pkt


def read_pcap(path: str | Path, limit: int | None = None):
    """Yield Pkt objects in capture order. Non-IP frames use their MAC addresses as host identifiers."""
    from scapy.all import ARP, Ether, IP, IPv6, PcapReader, TCP, UDP

    with PcapReader(str(path)) as reader:
        for i, p in enumerate(reader):
            if limit is not None and i >= limit:
                return
            eth = p.getlayer(Ether)
            smac, dmac = (eth.src, eth.dst) if eth else ("", "")
            if p.haslayer(IP):
                sip, dip = p[IP].src, p[IP].dst
            elif p.haslayer(IPv6):
                sip, dip = p[IPv6].src, p[IPv6].dst
            elif p.haslayer(ARP):
                sip, dip = p[ARP].psrc, p[ARP].pdst
            else:
                sip, dip = smac, dmac
            sport = dport = 0
            for layer in (TCP, UDP):
                if p.haslayer(layer):
                    sport, dport = int(p[layer].sport), int(p[layer].dport)
                    break
            yield Pkt(float(p.time), float(len(p)), smac, dmac, sip, dip, sport, dport)


DEVICE = ("02:00:00:00:00:10", "192.168.50.10")
CLOUD = ("02:00:00:00:00:01", "203.0.113.5")      # documentation range, never routable
VICTIM = ("02:00:00:00:00:50", "192.168.50.50")


def generate(path: str | Path, plan: list[tuple[str, float]], seed: int = 0, rate: float = 5.0, flood_rate: float = 400.0) -> list[dict]:
    """Write a pcap following `plan` = [("benign" | "syn_flood" | "udp_flood" | "scan", seconds), ...].

    Returns the ground-truth log: one record per segment with its start and end time."""
    from scapy.all import Ether, IP, TCP, UDP, Raw, wrpcap

    rng = random.Random(seed)
    packets, log, t = [], [], 1_700_000_000.0

    def add(pkt, when):
        pkt.time = when
        packets.append(pkt)

    for kind, seconds in plan:
        start, end = t, t + seconds
        while t < end:
            if kind == "benign":
                t += rng.expovariate(rate)
                up = rng.random() < 0.5
                src, dst = (DEVICE, CLOUD) if up else (CLOUD, DEVICE)
                size = rng.choice((54, 66, 120, 400, 1400))
                add(Ether(src=src[0], dst=dst[0]) / IP(src=src[1], dst=dst[1]) / TCP(sport=443 if not up else 50000, dport=50000 if not up else 443, flags="PA") / Raw(b"x" * max(0, size - 54)), t)
            elif kind == "syn_flood":
                t += rng.expovariate(flood_rate)
                add(Ether(src=DEVICE[0], dst=VICTIM[0]) / IP(src=DEVICE[1], dst=VICTIM[1]) / TCP(sport=rng.randint(1024, 65535), dport=80, flags="S"), t)
            elif kind == "udp_flood":
                t += rng.expovariate(flood_rate)
                add(Ether(src=DEVICE[0], dst=VICTIM[0]) / IP(src=DEVICE[1], dst=VICTIM[1]) / UDP(sport=rng.randint(1024, 65535), dport=rng.randint(1, 1024)) / Raw(b"u" * rng.randint(20, 1000)), t)
            elif kind == "scan":
                t += rng.expovariate(flood_rate / 4)
                add(Ether(src=DEVICE[0], dst=VICTIM[0]) / IP(src=DEVICE[1], dst=f"192.168.50.{rng.randint(2, 250)}") / TCP(sport=40000, dport=rng.choice((22, 23, 80, 2323, 8080)), flags="S"), t)
            else:
                raise ValueError(f"unknown segment {kind}")
        log.append({"kind": kind, "start": start, "end": t})
    wrpcap(str(path), packets)
    return log
