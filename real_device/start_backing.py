"""Start the real chain (Hardhat) and the private IPFS node for the real-device federation walkthrough, reusing
exactly the same start-up code scripts/start_demo.py uses for its own demo, so the ports and behaviour match the
rest of the project. Leaves both running in the background (Ctrl-C this process to stop them).

    python -m real_device.start_backing

Prints the RPC URL and the IPFS API URL once both are up (or says which one fell back and why).
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import start_demo as sd  # noqa: E402


def main() -> None:
    sd.LOGS.mkdir(exist_ok=True)
    procs: list = []
    ipfs_procs: list = []
    sd.start_chain(procs)
    sd.start_ipfs(ipfs_procs)
    chain_up = sd.port_open(sd.RPC_PORT)
    ipfs_up = sd.port_open(sd.IPFS_API_PORT)
    print(f"chain_rpc={'http://127.0.0.1:%d' % sd.RPC_PORT if chain_up else ''}")
    print(f"ipfs_api={'http://127.0.0.1:%d' % sd.IPFS_API_PORT if ipfs_up else ''}")
    print("Press Ctrl-C to stop both.")
    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        pass
    finally:
        sd.stop_all(procs + ipfs_procs)


if __name__ == "__main__":
    main()
