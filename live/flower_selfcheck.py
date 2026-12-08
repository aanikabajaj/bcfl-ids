"""Run real Flower rounds between three edge agents and a coordinator on localhost, then print what happened as JSON.

    python -m live.flower_selfcheck [--verify] [--zk]     # --zk: with --verify, each update is also proved in zero knowledge

Flower's gRPC server keeps non-daemon threads alive, so this exits with os._exit once it has printed its result.
"""
from __future__ import annotations

import json
import os
import sys
import tempfile
from pathlib import Path

import numpy as np

from bcfl_ae.federated import ae_config
from bcfl_ae.model import initial_weights
from bcfl_ids.config import ARTIFACTS_DIR
from live import lab
from live.edge import EdgeAgent
from live.extractor import NAMES
from live.federation import Coordinator, ModelRegistry
from live.scoring import ModelBundle


def main(port: int = 8097, verify: bool = False, zk: bool = False) -> dict:
    from live.flower_bus import FlowerBus

    lab_model = ARTIFACTS_DIR / "ae_lab"
    bundle = ModelBundle.load(lab_model) if (lab_model / "model.npz").exists() else ModelBundle(initial_weights(0).numpy(), np.zeros(115, np.float32), np.ones(115, np.float32), 1.0, 80, {}, list(NAMES))
    bundle.threshold = 1e9 if not (lab_model / "model.npz").exists() else bundle.threshold
    agents = {d: EdgeAgent(d, bundle, seed=1) for d in (5, 6, 8)}
    for d, a in agents.items():
        a.process(lab.benign(d, 0, 0.0, 900.0).to_pkts())
    out = {"ready": {str(d): a.ready() for d, a in agents.items()}}
    reg = Path(tempfile.mkdtemp(prefix="flower_reg_"))
    coord = Coordinator(bundle, ModelRegistry(reg), ae_config(defence="proposed", lr=1e-4))
    started = None
    if verify:  # signed updates and reports over Flower, then a re-check
        from live.audit import start_verifying, verify_run

        started = start_verifying(coord, agents, reg, ipfs=False, proofs={"mode": "align", "enforce": "proof"} if zk else None)
    bus = FlowerBus(coord, agents, port=port, round_timeout=60.0)
    bus.start(connect_timeout=40.0)
    rounds = []
    for n in (1, 2):
        rec = bus.run_round(n)
        rounds.append({"round": rec["round"], "version": rec.get("version"), "participants": sorted(rec.get("participants", [])), "threshold": rec.get("threshold"), "accepted": rec.get("accepted")})
    out.update({"rounds": rounds, "registry_latest": coord.registry.latest()})
    if started:
        out["verify"] = verify_run(coord, started)
        out["verify"]["signed_updates"] = sum(len(r["updates"]) for r in coord.audit.rounds)
    return out


if __name__ == "__main__":
    try:
        result = main(verify="--verify" in sys.argv, zk="--zk" in sys.argv)
    except Exception as exc:  # noqa: BLE001
        result = {"error": f"{type(exc).__name__}: {exc}"}
    print("RESULT " + json.dumps(result), flush=True)
    sys.stdout.flush()
    os._exit(0)
