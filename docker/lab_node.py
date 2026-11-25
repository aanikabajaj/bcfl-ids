#!/usr/bin/env python3
"""One node of the container lab. Runs inside a container on an INTERNAL Docker network: nothing here can reach the internet.

  --role cloud   servers the devices talk to (TCP 80/443/1883/8883/31337, UDP 53/123/5004)
  --role device  ordinary behaviour of an IoT device (heartbeats, DNS, media stream) plus attacks on a schedule
  --role sniff   writes every packet it sees to a pcap file (run it in the cloud container's network namespace)

The attacks are floods against the lab's own "cloud" container, in the style of the Mirai and Gafgyt families
(SYN / ACK / UDP floods, a junk stream). They exist only to give the detector something to find.
"""
from __future__ import annotations

import argparse
import json
import random
import socket
import struct
import threading
import time

CLOUD_PORTS_TCP = (80, 443, 1883, 8883, 31337)
CLOUD_PORTS_UDP = (53, 123, 5004)


# ------------------------------------------------------------------ cloud
def serve_tcp(port: int) -> None:
    s = socket.socket(); s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1); s.bind(("0.0.0.0", port)); s.listen(128)

    def handle(c):
        try:
            while True:
                data = c.recv(4096)
                if not data:
                    break
                if port != 31337:
                    c.sendall(b"ok" * 30)
        except OSError:
            pass
        finally:
            c.close()

    while True:
        c, _ = s.accept()
        threading.Thread(target=handle, args=(c,), daemon=True).start()


def serve_udp(port: int) -> None:
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM); s.bind(("0.0.0.0", port))
    while True:
        data, addr = s.recvfrom(65535)
        if port in (53, 123):
            s.sendto(b"r" * (120 if port == 53 else 76), addr)


def run_cloud() -> None:
    for p in CLOUD_PORTS_TCP:
        threading.Thread(target=serve_tcp, args=(p,), daemon=True).start()
    for p in CLOUD_PORTS_UDP:
        threading.Thread(target=serve_udp, args=(p,), daemon=True).start()
    while True:
        time.sleep(3600)


# ------------------------------------------------------------------ sniffer
def run_sniff(out: str, iface: str | None) -> None:
    from scapy.all import PcapWriter, sniff

    writer = PcapWriter(out, append=False, sync=True)      # sync: every packet is flushed, so the host can read the file while it grows
    sniff(iface=iface, prn=writer.write, store=False)


# ------------------------------------------------------------------ device behaviour
def heartbeat(cloud: str, port: int, period: float, size: int) -> None:
    while True:
        try:
            s = socket.create_connection((cloud, port), timeout=5)
            s.settimeout(1.0)
            while True:
                s.sendall(b"h" * size)
                try:
                    s.recv(4096)
                except socket.timeout:
                    pass
                time.sleep(period * random.uniform(0.9, 1.1))
        except OSError:
            time.sleep(2)


def dns(cloud: str, mean_gap: float) -> None:
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM); s.settimeout(0.3)
    while True:
        time.sleep(random.expovariate(1 / mean_gap))
        s.sendto(b"q" * 70, (cloud, 53))
        try:
            s.recv(512)
        except socket.timeout:
            pass


def stream(cloud: str, on_mean: float, off_mean: float, rate: float, size: int) -> None:
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    while True:
        time.sleep(random.expovariate(1 / off_mean))
        end = time.time() + random.expovariate(1 / on_mean)
        while time.time() < end:
            s.sendto(b"m" * size, (cloud, 5004))
            time.sleep(random.expovariate(rate))


def ntp(cloud: str, period: float) -> None:
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM); s.settimeout(0.3)
    while True:
        time.sleep(period * random.uniform(0.8, 1.2))
        s.sendto(b"t" * 48, (cloud, 123))
        try:
            s.recv(512)
        except socket.timeout:
            pass


PROFILES = {
    "thermostat": lambda c: [(heartbeat, (c, 1883, 10.0, 120)), (dns, (c, 45.0))],
    "camera": lambda c: [(heartbeat, (c, 8883, 20.0, 70)), (dns, (c, 45.0)), (stream, (c, 60.0, 40.0, 80.0, 1000))],
    "doorbell": lambda c: [(heartbeat, (c, 8883, 15.0, 60)), (dns, (c, 45.0)), (stream, (c, 8.0, 100.0, 60.0, 1200))],
    # five more device types for the larger container lab (live/docker_big.py)
    "smart_plug": lambda c: [(heartbeat, (c, 443, 30.0, 90)), (dns, (c, 120.0))],
    "sensor": lambda c: [(heartbeat, (c, 1883, 5.0, 40)), (dns, (c, 90.0))],
    "speaker": lambda c: [(heartbeat, (c, 8883, 25.0, 80)), (dns, (c, 40.0)), (stream, (c, 20.0, 60.0, 30.0, 600))],
    "hub": lambda c: [(heartbeat, (c, 443, 15.0, 100)), (heartbeat, (c, 1883, 10.0, 60)), (heartbeat, (c, 80, 40.0, 150)), (dns, (c, 30.0))],
    "lightbulb": lambda c: [(heartbeat, (c, 80, 20.0, 50)), (ntp, (c, 60.0)), (dns, (c, 150.0))],
}


# ------------------------------------------------------------------ attacks (against the lab's own cloud container only)
def flood(kind: str, me: str, cloud: str, seconds: float, intensity: float) -> None:
    from scapy.all import IP, TCP, UDP, Raw

    raw = socket.socket(socket.AF_INET, socket.SOCK_RAW, socket.IPPROTO_RAW)
    end = time.time() + seconds
    if kind == "gafgyt_junk":
        s = socket.create_connection((cloud, 31337), timeout=5)
        while time.time() < end:
            s.sendall(bytes(random.randrange(32, 126) for _ in range(random.randint(5, 60))))
            time.sleep(random.expovariate(120 * intensity))
        s.close()
        return
    rate = {"mirai_syn": 300, "mirai_ack": 250, "mirai_udp": 250, "mirai_udpplain": 500}[kind] * intensity
    while time.time() < end:
        sport = random.randint(1024, 65535)
        if kind == "mirai_syn":
            pkt = IP(src=me, dst=cloud) / TCP(sport=sport, dport=80, flags="S")
        elif kind == "mirai_ack":
            pkt = IP(src=me, dst=cloud) / TCP(sport=sport, dport=80, flags="A") / Raw(b"a" * random.randint(0, 512))
        elif kind == "mirai_udp":
            pkt = IP(src=me, dst=cloud) / UDP(sport=sport, dport=random.randint(1, 65535)) / Raw(b"u" * random.randint(1, 1400))
        else:
            pkt = IP(src=me, dst=cloud) / UDP(sport=40000, dport=53) / Raw(b"p" * 512)
        raw.sendto(bytes(pkt), (cloud, 0))
        time.sleep(random.expovariate(rate))


def run_attacks(schedule: str, me: str, cloud: str, name: str, truth: str, t0: float) -> None:
    for item in sorted(schedule.split(","), key=lambda s: float(s.split("@")[1].split(":")[0])) if schedule else []:
        kind, rest = item.split("@")
        fields = [float(x) for x in rest.split(":")]
        start, dur = fields[0], fields[1]
        intensity = fields[2] if len(fields) > 2 else 1.0     # optional third field: fraction of the nominal packet rate
        time.sleep(max(0.0, t0 + start - time.time()))
        a = time.time()
        flood(kind, me, cloud, dur, intensity)
        with open(truth, "a") as f:
            f.write(json.dumps({"device": name, "ip": me, "kind": kind, "start": a, "end": time.time(), "intensity": intensity}) + "\n")


def run_device(args) -> None:
    cloud = socket.gethostbyname(args.cloud)
    me = socket.gethostbyname(socket.gethostname())
    for fn, a in PROFILES[args.profile](cloud):
        threading.Thread(target=fn, args=a, daemon=True).start()
    t0 = time.time()
    with open(args.truth, "a") as f:
        f.write(json.dumps({"device": args.name, "ip": me, "kind": "started", "start": t0, "end": t0}) + "\n")
    run_attacks(args.attacks, me, cloud, args.name, args.truth, t0)
    while True:
        time.sleep(3600)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--role", required=True, choices=("cloud", "device", "sniff"))
    p.add_argument("--name", default="dev")
    p.add_argument("--profile", default="thermostat", choices=tuple(PROFILES))
    p.add_argument("--cloud", default="cloud")
    p.add_argument("--attacks", default="", help="kind@start_seconds:duration_seconds,... relative to this container's start")
    p.add_argument("--truth", default="/capture/truth.jsonl")
    p.add_argument("--out", default="/capture/lab.pcap")
    p.add_argument("--iface", default=None)
    a = p.parse_args()
    {"cloud": lambda: run_cloud(), "sniff": lambda: run_sniff(a.out, a.iface), "device": lambda: run_device(a)}[a.role]()


if __name__ == "__main__":
    main()
