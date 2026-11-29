"""Start the server, the fog nodes and nine devices as separate programs, then audit the run as an outsider would.

    python -m distributed.run --rounds 5                          proposed defence, honest devices
    python -m distributed.run --defence fog --attack sign_flip --attackers 1,4,7
    python -m distributed.run --chain http://127.0.0.1:8545 --ipfs   (start the chain and IPFS node first)

The auditor takes each device's address from what that device published itself, not from the server. All of this runs
on one computer: it shows that the parts are separate programs with separate keys, not separate machines.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

from bcfl_ids.chain import ChainLedger, audit
from bcfl_ids.config import DEMO_DIR, DEVICE_IDS, FOG_GROUPS, FOG_OF, ROOT, RUNTIME_DIR
from bcfl_ids.metrics import summarise
from bcfl_ids.model import Detector, load_flat
from bcfl_ids.reverify import recheck_run
from bcfl_ids.scaler import scale_from_bytes
from bcfl_ids.simulator import ClientData, evaluate_cube
from bcfl_ids.storage import DEFAULT_IPFS_API, IpfsClient, UpdateStore, cid_from_hash

from .device import DEVICE_ATTACKS


def _wait_for(path: Path, proc: subprocess.Popen, seconds: float = 120) -> int:
    deadline = time.time() + seconds
    while time.time() < deadline:
        if path.exists():
            return int(path.read_text())
        if proc.poll() is not None:
            break
        time.sleep(0.1)
    raise RuntimeError(f"{path.name} never appeared")


def launch(run_dir: Path, data: Path, defence="proposed", rounds=5, seed=1, batch_size=128, attack="none", attackers=(), chain="", ipfs=False,
           misbehave: dict[int, str] | None = None, threads=1, timeout=300) -> dict:
    run_dir.mkdir(parents=True, exist_ok=True)
    for old in (*run_dir.glob("*.port"), *run_dir.glob("published/*.json"), *run_dir.glob("outcome.json")):
        old.unlink()
    common = ["--run-dir", str(run_dir), "--threads", str(threads), "--timeout", str(timeout)]
    procs: dict[str, subprocess.Popen] = {}

    def start(name: str, module: str, *extra: str) -> subprocess.Popen:
        log = open(run_dir / f"{name}.log", "w")
        procs[name] = subprocess.Popen([sys.executable, "-m", f"distributed.{module}", *common, *extra], cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
        log.close()
        return procs[name]

    try:
        server = start("server", "server", "--defence", defence, "--rounds", str(rounds), "--seed", str(seed), "--batch-size", str(batch_size),
                       *(["--chain", chain] if chain else []), *(["--ipfs"] if ipfs else []))
        port = _wait_for(run_dir / "server.port", server)
        ports = {d: port for d in DEVICE_IDS}
        if defence == "fog":
            fogs = {name: start(f"fog_{name}", "fog", "--fog", name, "--server-port", str(port)) for name in FOG_GROUPS}
            fog_ports = {name: _wait_for(run_dir / f"fog_{name}.port", proc) for name, proc in fogs.items()}
            ports = {d: fog_ports[FOG_OF[d]] for d in DEVICE_IDS}
        for d in DEVICE_IDS:
            start(f"device_{d}", "device", "--device", str(d), "--data", str(data), "--port", str(ports[d]),
                  "--attack", attack if d in attackers else "none", "--misbehave", (misbehave or {}).get(d, ""))
        if server.wait(timeout=timeout * 2) != 0:
            raise RuntimeError("the server failed:\n" + (run_dir / "server.log").read_text()[-2000:])
        for name, proc in procs.items():
            proc.wait(timeout=60)
    finally:
        for proc in procs.values():
            if proc.poll() is None:
                proc.kill()
    return json.loads((run_dir / "outcome.json").read_text())


def audit_run(run_dir: Path, outcome: dict) -> dict:
    """Everything an outsider can check: the records against the ledger, and every decision against the stored files."""
    published = {json.loads(f.read_text())["device"]: json.loads(f.read_text())["address"] for f in (run_dir / "published").glob("*.json")}
    config = outcome["config"]
    if outcome["chain"]:
        ledger = ChainLedger.attach(outcome["chain"]["address"], outcome["chain"]["rpc"])
        entries, models, scale, keys = ledger.entries, ledger.models, ledger.scale, ledger.device_keys
    else:
        saved = outcome["ledger"]
        entries, models, scale = saved["entries"], saved["models"], saved["scale"]
        keys = {int(k): v for k, v in saved["device_keys"].items()}
        scale = {"scale_hash": scale["scale_hash"], "stats": {int(k): v for k, v in scale["stats"].items()}}
    store = UpdateStore(run_dir / "store", IpfsClient(DEFAULT_IPFS_API))
    sizes = {int(k): v for k, v in outcome["sizes"].items()}
    result = recheck_run(config, entries, models, sizes, store, scale, keys, published)
    result["records_match_ledger"] = audit(outcome["records"], entries)["valid"]
    return result


def score(run_dir: Path, outcome: dict, data: Path, attackers=()) -> dict:
    """Evaluate the final model on the test rows. Neither the server nor a device ever holds all of these."""
    scale_hash = (outcome["ledger"] or {}).get("scale", {}).get("scale_hash") if not outcome["chain"] else ChainLedger.attach(outcome["chain"]["address"], outcome["chain"]["rpc"]).scale["scale_hash"]
    store = UpdateStore(run_dir / "store", IpfsClient(DEFAULT_IPFS_API))
    scale = scale_from_bytes(store.get(cid_from_hash(scale_hash)))
    model = Detector()
    load_flat(model, torch.from_numpy(np.frombuffer((run_dir / "final_weights.bin").read_bytes(), dtype=np.float32).copy()))
    with np.load(data) as arrays:
        clients = [ClientData(d, None, None, arrays[f"x_test_{d}"], arrays[f"y_test_{d}"]) for d in DEVICE_IDS]
    return summarise(evaluate_cube(model, clients, scale), list(attackers))


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, default=DEMO_DIR / "demo_data.npz")
    p.add_argument("--run-dir", type=Path, default=RUNTIME_DIR / "distributed")
    p.add_argument("--defence", choices=("proposed", "fog"), default="proposed")
    p.add_argument("--rounds", type=int, default=5)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--attack", choices=DEVICE_ATTACKS, default="none")
    p.add_argument("--attackers", default="", help="device numbers, e.g. 1,4,7")
    p.add_argument("--chain", default="")
    p.add_argument("--ipfs", action="store_true")
    args = p.parse_args()
    attackers = [int(a) for a in args.attackers.split(",") if a]
    started = time.time()
    outcome = launch(args.run_dir, args.data, args.defence, args.rounds, args.seed, attack=args.attack, attackers=attackers, chain=args.chain, ipfs=args.ipfs)
    checked = audit_run(args.run_dir, outcome)
    final = score(args.run_dir, outcome, args.data, attackers)
    (args.run_dir / "audit.json").write_text(json.dumps(checked))
    rejected = sorted({r["client"] for r in outcome["records"] if not r["gate_passed"]})
    print(f"{args.rounds} rounds in {time.time() - started:.0f} s | macro F1 {final['macro_f1']:.3f} | devices with a rejected update: {rejected or 'none'}")
    print(f"records match the ledger: {checked['records_match_ledger']} | re-check valid: {checked['valid']} | scale: {checked['scale']} | "
          f"signatures: {checked['signatures']} | files: {checked['files_checked']} | stored on IPFS: {outcome['ipfs']['ipfs_files']}")
    for problem in checked["problems"][:5]:
        print("  problem:", problem)


if __name__ == "__main__":
    main()
