"""Live service: WebSocket event stream plus control endpoints and the live dashboard page.

    python -m live.app            # http://127.0.0.1:8001/live  (binds to localhost only)

Two modes share one page and one WebSocket:
  replay  recorded N-BaIoT rows through the dataset-trained autoencoder (live.stream.Engine)
  lab     packets from the virtual lab -> feature extractor -> lab-trained autoencoder, optional federated rounds (live.lab_engine)
"""
from __future__ import annotations

import json
import os
from pathlib import Path

from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from bcfl_ids.config import CLASSES, DEVICES, ROOT

from .lab_engine import AE_LAB, LAB_SCENARIOS, OPEN_SCENARIOS, LabEngine
from .real_engine import RealEngine
from .scoring import AE_DIR, ModelBundle, Scorer
from .stream import SCENARIOS, Engine, ReplaySource

FRONTEND = ROOT / "frontend"

app = FastAPI(title="BCFL-IDS live", version="0.2")
scorer = Scorer(ModelBundle.load())
engine = Engine(scorer, ReplaySource())
lab_engine = LabEngine()
real_engine = RealEngine()
ENGINES = {"replay": engine, "lab": lab_engine, "real": real_engine}
current = {"mode": "replay"}


def active():
    return ENGINES[current["mode"]]


class StartRequest(BaseModel):
    mode: str | None = None
    rate: int | None = Field(None, ge=1, le=5000)
    devices: list[int] | None = None
    scenario: str | None = None
    loop: bool | None = None
    speed: float | None = Field(None, ge=1, le=40)
    federate: bool | None = None
    safeguards: str | None = None
    round_seconds: float | None = Field(None, ge=10, le=3600)
    attack: str | None = None
    n_attackers: int | None = Field(None, ge=1, le=3)
    extra_rules: bool | None = None
    verify: bool | None = None
    zk: str | None = None
    zk_prover: str | None = None
    new_destinations: bool | None = None
    source: str | None = None   # real mode: a real_device/captures/<name> folder; "" or unset auto-detects the newest capture
    chain_rpc: str | None = None   # real mode: a real chain's RPC URL (real_device/start_backing.py); "" or unset = the in-memory ledger only
    federate_device: str | None = None   # real mode: which real device federates (default "android")


class ConfirmRequest(BaseModel):
    mistakes: bool = False


def status_of(eng) -> dict:
    if eng is lab_engine:
        meta = json.loads((AE_LAB / "meta.json").read_text()) if (AE_LAB / "meta.json").exists() else {}
        return {**eng.status(), "model": meta, "window": eng.window}
    if eng is real_engine:
        return {**eng.status(), "model": {"description": "One autoencoder per phone, fitted to that phone's own normal traffic (real_device/)."}, "window": eng.window}
    return {**eng.status(), "mode": "replay", "model": scorer.meta, "window": scorer.window}


@app.get("/api/live/status")
def status() -> dict:
    return status_of(active())


@app.get("/api/live/options")
def options(mode: str = "replay") -> dict:
    if mode == "lab":
        return {"mode": "lab", "scenarios": {k: [{"family": v[1], "seconds": v[0][1] - v[0][0]}] for k, v in LAB_SCENARIOS.items()},
                "devices": [{"id": d, "name": lab_engine.names[d]} for d in lab_engine.devices], "classes": list(CLASSES), "open_scenarios": OPEN_SCENARIOS}
    if mode == "real":
        return {"mode": "real", "scenarios": {}, "open_scenarios": {"live": "whatever real_device/live_capture.ps1 is recording now, or the most recent finished capture"},
                "devices": [{"id": n, "name": real_engine.names[n]} for n in real_engine.devices], "classes": [], "families_by_device": {},
                "name_aliases": real_engine.names}   # also keyed by the numeric federation device id: live/federation.py round records use that, not the string name
    return {
        "mode": "replay",
        "scenarios": {k: [{"family": f, "seconds": s} for f, s in v] for k, v in SCENARIOS.items()},
        "devices": [{"id": d, "name": DEVICES[d][0]} for d in engine.source.devices],
        "classes": list(CLASSES),
        "families_by_device": {str(d): engine.source.families(d) for d in engine.source.devices},
    }


def _configure(eng, req: StartRequest) -> None:
    try:
        if eng is lab_engine:
            eng.configure(scenario=req.scenario, speed=req.speed, federate=req.federate, round_seconds=req.round_seconds, attack=req.attack, n_attackers=req.n_attackers, safeguards=req.safeguards, extra_rules=req.extra_rules, verify=req.verify, zk=req.zk, zk_prover=req.zk_prover, new_destinations=req.new_destinations)
        elif eng is real_engine:
            eng.configure(source=req.source, federate=req.federate, verify=req.verify, zk=req.zk, zk_prover=req.zk_prover, chain_rpc=req.chain_rpc, federate_device=req.federate_device)
        else:
            eng.configure(req.rate, req.devices, req.scenario, req.loop)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc


@app.post("/api/live/configure")
def configure(req: StartRequest) -> dict:
    _configure(active(), req)
    return status_of(active())


@app.post("/api/live/start")
async def start(req: StartRequest) -> dict:  # async so the engine task is created on the server's event loop
    mode = req.mode or current["mode"]
    if mode not in ENGINES:
        raise HTTPException(422, f"unknown mode {mode}")
    for name, eng in ENGINES.items():
        if name != mode and eng.running:
            await eng.stop()
    current["mode"] = mode
    eng = active()
    _configure(eng, req)
    eng.start()
    return status_of(eng)


@app.post("/api/live/stop")
async def stop() -> dict:
    await active().stop()
    return status_of(active())


def _operator(action) -> dict:
    if current["mode"] != "lab":
        raise HTTPException(422, "this is a lab-mode action")
    try:
        action()
    except ValueError as exc:
        raise HTTPException(409, str(exc)) from exc
    return status_of(lab_engine)


@app.post("/api/live/lab/change")
async def lab_change() -> dict:
    return _operator(lab_engine.request_change)


@app.post("/api/live/lab/confirm")
async def lab_confirm(req: ConfirmRequest) -> dict:
    return _operator(lambda: lab_engine.request_confirm(req.mistakes))


@app.post("/api/live/model/reload")
def reload_model() -> dict:
    """Hot-swap the dataset model from artifacts/ae without stopping the replay stream."""
    version = scorer.swap(ModelBundle.load(AE_DIR))
    return {"model_version": version, "threshold": scorer.threshold}


@app.websocket("/ws/live")
async def live_socket(ws: WebSocket) -> None:
    await ws.accept()
    for eng in ENGINES.values():
        eng.listeners.add(ws)
    await ws.send_text(json.dumps({"type": "hello", "status": status_of(active())}, default=float))
    try:
        while True:
            await ws.receive_text()  # clients send nothing; this keeps the socket open until they leave
    except WebSocketDisconnect:
        pass
    finally:
        for eng in ENGINES.values():
            eng.listeners.discard(ws)


@app.get("/live")
def live_page() -> FileResponse:
    return FileResponse(Path(FRONTEND) / "live.html")


app.mount("/static", StaticFiles(directory=FRONTEND), name="static")


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=int(os.environ.get("BCFL_LIVE_PORT", "8001")), log_level="warning")
