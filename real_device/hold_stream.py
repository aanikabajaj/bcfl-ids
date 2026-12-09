"""Hold a phone's DroidCam video stream open and throw the pictures away, so the phone sends steady camera traffic to this laptop.

    python -m real_device.hold_stream --url http://192.168.1.14:4747/video --seconds 300 --out real_device/captures/test1

Writes two small logs into --out: stream_log.csv (epoch seconds and bytes received in each second) and events.jsonl (start, connect,
error, stop). Nothing from the video is kept. Use only against your own phone on your own network.
"""
from __future__ import annotations

import argparse
import http.client
import json
import time
import urllib.parse
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", required=True)
    ap.add_argument("--seconds", type=float, default=0, help="how long to hold the stream; 0 = until Ctrl-C")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    ev = open(out / "events.jsonl", "a", encoding="utf-8")
    log = open(out / "stream_log.csv", "a", encoding="utf-8")
    if log.tell() == 0:
        log.write("epoch_s,bytes\n")

    def event(name: str, **kw) -> None:
        ev.write(json.dumps({"t": time.time(), "event": name, **kw}) + "\n"); ev.flush()

    t_end = time.time() + a.seconds if a.seconds > 0 else float("inf")
    event("start", url=a.url, seconds=a.seconds)
    sec, got, total = int(time.time()), 0, 0
    try:
        while time.time() < t_end:
            try:
                u = urllib.parse.urlparse(a.url)               # http.client, not urllib: urllib sends "Connection: close", which the iPhone app obeys
                conn = http.client.HTTPConnection(u.hostname, u.port or 80, timeout=10)
                conn.request("GET", u.path or "/", headers={"Connection": "keep-alive"})
                r = conn.getresponse()
                event("connected", status=r.status)
                while time.time() < t_end:
                    b = r.read1(65536)
                    if not b:
                        event("closed_by_phone"); break
                    got += len(b); total += len(b)
                    now = int(time.time())
                    if now != sec:
                        log.write(f"{sec},{got}\n"); log.flush(); sec, got = now, 0
            except Exception as e:                              # phone asleep, Wi-Fi drop, app closed: note it and try again
                event("error", kind=type(e).__name__, message=str(e)[:200]); time.sleep(2)
    except KeyboardInterrupt:
        pass
    finally:
        event("stop", bytes_total=total)
        ev.close(); log.close()
        print(f"stopped: {total / 1e6:.1f} MB received")


if __name__ == "__main__":
    main()
