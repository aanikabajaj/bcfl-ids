#!/usr/bin/env python3
"""Start the live dashboard (dataset replay and lab packets) on http://127.0.0.1:8001/live and open it. Stop with Ctrl-C.

Needs the lab model: run `python -m experiments_ae.build_lab` and `python -m experiments_ae.lab_ae build ...` once (docs/REALTIME.md).
Add --chain to also start a local Hardhat chain on port 8545 for the batched trust ledger.
"""
from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import time
import webbrowser
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PORT = int(os.environ.get("BCFL_LIVE_PORT", "8001"))


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--chain", action="store_true", help="also start a local Hardhat node on port 8545")
    p.add_argument("--no-browser", action="store_true")
    a = p.parse_args()
    if not (ROOT / "artifacts" / "ae" / "model.npz").exists():
        raise SystemExit("artifacts/ae/model.npz is missing: run python -m experiments_ae.build_ae --frac 0.10 first.")
    if not (ROOT / "artifacts" / "ae_lab" / "model.npz").exists():
        print("Note: artifacts/ae_lab is missing, so the 'lab packets' mode will not start (see docs/REALTIME.md).")
    procs = []
    try:
        if a.chain and shutil.which("npx"):
            procs.append(subprocess.Popen([shutil.which("npx"), "hardhat", "node", "--hostname", "127.0.0.1", "--port", "8545"], cwd=ROOT / "blockchain", stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL))
            print("Chain: starting on port 8545")
        procs.append(subprocess.Popen([sys.executable, "-m", "live.app"], cwd=ROOT))
        time.sleep(4)
        url = f"http://127.0.0.1:{PORT}/live"
        print("Live dashboard:", url)
        if not a.no_browser:
            webbrowser.open(url)
        procs[-1].wait()
    except KeyboardInterrupt:
        pass
    finally:
        for pr in procs:
            if os.name == "nt":
                subprocess.run(["taskkill", "/PID", str(pr.pid), "/T", "/F"], capture_output=True)
            else:
                pr.terminate()


if __name__ == "__main__":
    main()
