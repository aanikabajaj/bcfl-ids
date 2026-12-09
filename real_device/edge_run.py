"""Run the project's own edge agent (live/edge.py EdgeAgent, own-model mode) on a real phone's packets, in capture order.

One agent per phone, each fed only that phone's packets, scored with that phone's own model (artifacts/real_models/<phone>).
Prints and saves every alert with the features that explain it. Source is a headers-only pcap (replay) or a folder of chunks that a
live capture keeps adding (see real_device/live_capture.ps1); both go through the same code, so the live run is the replayed run in real time.

Replay of the unseen half of the normal hour (the false-alarm check):
    python -m real_device.edge_run --pcap real_device/captures/normal1/headers.pcap --features real_device/captures/normal1/features.npz --from-frac 0.55 --out real_device/captures/normal1/edge_replay.json
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from bcfl_ids.config import ARTIFACTS_DIR
from live.edge import EdgeAgent
from live.scoring import ModelBundle, TimedVote

from .pcaplite import read_headers_pcap

REAL_DIR = ARTIFACTS_DIR / "real_models"
PHONES = {"android": ("192.168.1.14", 1), "iphone": ("192.168.1.33", 2)}


def make_agents(vote_rows: int, vote_seconds: float, min_rows: int) -> dict:
    agents = {}
    for name, (ip, dev) in PHONES.items():
        a = EdgeAgent(dev, ModelBundle.load(REAL_DIR / name), threshold_mode="global", own_model=True)
        a.vote = TimedVote(vote_rows, vote_seconds, min_rows)     # the live vote, sized for a phone sending thousands of packets a second
        a.min_rows = 10**12                                       # never takes part in federated rounds
        agents[name] = a
    return agents


class Runner:
    def __init__(self, agents: dict, t_from: float = 0.0, batch: int = 4000) -> None:
        self.agents, self.t_from, self.batch = agents, t_from, batch
        self.ip2name = {ip: n for n, (ip, _d) in PHONES.items()}
        self.buf = {n: [] for n in agents}
        self.events: list[dict] = []
        self.rows = {n: 0 for n in agents}
        self.flagged = {n: 0 for n in agents}
        self.in_alert = {n: False for n in agents}
        self.t_last = 0.0
        self.first_t = 0.0
        # live_capture.ps1 stops and restarts pktmon between pieces, leaving a real gap (about 1 s) with no capture,
        # not a real pause in the phones' traffic. Left alone, every decayed statistic (live/extractor.py: IncStat.decay,
        # dt = t - last update) would apply a much bigger decay step than really happened, and the jitter features
        # would read the gap as the device going quiet - both show up as alerts right at each piece boundary (verified
        # offline: 77 false alerts in 15 minutes of normal traffic without this, 1 with it). Fix: track each piece's
        # true gap from the raw capture clock and subtract the running total from every packet's time before it
        # reaches the agent, so the detector sees one continuous timeline with the dead time removed.
        self.raw_last_t: float | None = None
        self.gap_offset = 0.0

    def start_piece(self, first_raw_t: float) -> None:
        if self.raw_last_t is not None:
            gap = first_raw_t - self.raw_last_t
            if gap > 0:
                self.gap_offset += gap

    def end_piece(self, last_raw_t: float) -> None:
        self.raw_last_t = last_raw_t

    def feed(self, p) -> None:
        n = self.ip2name.get(p.src_ip) or self.ip2name.get(p.dst_ip)
        if n is None:
            return
        self.buf[n].append(p)
        if len(self.buf[n]) >= self.batch:
            self.flush(n)

    def flush(self, n: str | None = None) -> None:
        for name in ([n] if n else list(self.buf)):
            pk, self.buf[name] = self.buf[name], []
            if not pk:
                continue
            ag = self.agents[name]
            out = ag.process(pk)
            self.t_last = max(self.t_last, float(out["t"][-1]))
            live = out["t"] >= self.t_from                       # earlier packets only warm the extractor
            self.rows[name] += int(live.sum()); self.flagged[name] += int((out["flag"] & live).sum())
            for i in np.flatnonzero(out["alert"] & live):
                if not self.in_alert[name]:
                    self.events.append({"t": float(out["t"][i]), "phone": name, "error": float(out["error"][i]), "threshold": float(ag.threshold), "seen_at": time.time(),
                                        "why": ag.scorer.top_features(out["x"][i], 5)})
                    print(f"ALERT {name} at {out['t'][i]:.1f}: error {out['error'][i]:.2f} > {ag.threshold:.2f}; top features: "
                          + ", ".join(f['feature'] for f in self.events[-1]["why"][:3]), flush=True)
                self.in_alert[name] = True
            # alert state after each row so a following batch continues the same alert
            if len(out["alert"]):
                self.in_alert[name] = bool(out["alert"][-1])



def follow(run: "Runner", chunks: Path, seconds: float, warmup: float = 60.0) -> None:
    """Read finished chunk files in order as they appear; each is scored as soon as it is complete."""
    stop = chunks.parent / "STOP"
    done: set[str] = set()
    t0 = time.time()
    while True:
        new = sorted(p for p in chunks.glob("chunk_*.pcap") if p.name not in done)
        for p in new:
            pkts = list(read_headers_pcap(p))
            if pkts:
                run.start_piece(pkts[0].t)              # remove this piece's capture gap from the clock before scoring it
                for pk in pkts:
                    pk.t -= run.gap_offset
                    if run.first_t == 0.0:
                        run.first_t = pk.t
                        run.t_from = pk.t + warmup       # the first minute only warms the feature windows; alerts are not counted
                    run.feed(pk)
                run.end_piece(pkts[-1].t + run.gap_offset)  # raw time of this piece's last packet, for the next gap
            run.flush()
            done.add(p.name)
            print(f"{p.name}: scored, traffic up to {run.t_last:.1f}", flush=True)
        if (stop.exists() and not new) or (seconds and time.time() - t0 > seconds):
            return
        if not new:
            time.sleep(0.5)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pcap", default="")
    ap.add_argument("--chunks", default="", help="folder that live_capture.ps1 keeps filling; read until the STOP file appears there (its parent folder) or --seconds pass")
    ap.add_argument("--seconds", type=float, default=0.0, help="with --chunks: stop after this many seconds (0 = until STOP)")
    ap.add_argument("--features", default="", help="features.npz of the same capture, to find the split time")
    ap.add_argument("--from-frac", type=float, default=0.0, help="count alerts only after this share of the capture's duration")
    ap.add_argument("--warmup", type=float, default=60.0, help="with --chunks: seconds at the start that only warm the feature windows")
    ap.add_argument("--vote-rows", type=int, default=800)
    ap.add_argument("--vote-seconds", type=float, default=2.0)
    ap.add_argument("--min-rows", type=int, default=200)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    t_from = 0.0
    if a.features and a.from_frac:
        z = np.load(a.features)
        ts = np.concatenate([z[f"{n}_t"] for n in PHONES])
        t_from = float(ts.min() + a.from_frac * (ts.max() - ts.min()))
    run = Runner(make_agents(a.vote_rows, a.vote_seconds, a.min_rows), t_from)
    t0 = time.time(); n = 0
    if a.chunks:
        follow(run, Path(a.chunks), a.seconds, a.warmup)
        run.flush()
        hours = max(run.t_last - run.first_t, 1.0) / 3600
        res = {"mode": "live", "seconds_of_traffic": hours * 3600, "vote": [a.vote_rows, a.vote_seconds, a.min_rows], "rows": run.rows, "flagged": run.flagged,
               "alerts": {n_: sum(e["phone"] == n_ for e in run.events) for n_ in PHONES}, "events": run.events}
        Path(a.out).write_text(json.dumps(res, indent=1))
        print(json.dumps({k: v for k, v in res.items() if k != "events"}, indent=1))
        return
    t_start = t_from - 120.0 if t_from else 0.0                # warm the extractor for 2 minutes before the counted part
    for p in read_headers_pcap(a.pcap):
        if p.t < t_start:
            continue
        run.feed(p); n += 1
        if n % 1_000_000 == 0:
            print(f"{n:,} packets, {time.time() - t0:.0f}s", flush=True)
    run.flush()
    hours = (run.t_last - t_from) / 3600 if t_from else (run.t_last) / 3600
    res = {"counted_from": t_from, "hours_counted": hours, "vote": [a.vote_rows, a.vote_seconds, a.min_rows], "rows": run.rows, "flagged": run.flagged,
           "alerts": {n_: sum(e["phone"] == n_ for e in run.events) for n_ in PHONES}, "events": run.events}
    res["alerts_per_hour"] = {n_: res["alerts"][n_] / hours for n_ in PHONES}
    Path(a.out).write_text(json.dumps(res, indent=1))
    print(json.dumps({k: v for k, v in res.items() if k != "events"}, indent=1))


if __name__ == "__main__":
    main()

