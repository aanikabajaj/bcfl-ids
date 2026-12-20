"""Stopping the Hardhat nodes the tests start."""
import os
import signal
import subprocess
import time


def stop_node(proc: subprocess.Popen) -> None:
    """Stop `npx hardhat node` and the node process under it. The node must have been started with start_new_session=True:
    on Linux, stopping npx alone leaves the node running and holding its port, and later tests find the chain still up."""
    if os.name == "nt":
        subprocess.run(["taskkill", "/PID", str(proc.pid), "/T", "/F"], capture_output=True)
    else:
        os.killpg(proc.pid, signal.SIGTERM)
    proc.wait(timeout=10)
    if os.name != "nt":                      # npx can exit before the node does: wait until the whole group is gone
        deadline = time.time() + 10
        while time.time() < deadline:
            try:
                os.killpg(proc.pid, 0)
            except ProcessLookupError:
                return
            time.sleep(0.1)
