"""Saved zero-knowledge runs of the separate-programs system, for the dashboard. It reads what `python -m distributed.run --zk`
left on disk and can audit it again; it starts no run and makes no proof.

Runs are looked for in runtime/ (the folder itself and its subfolders), or in the folder named by BCFL_ZK_RUNS."""
from __future__ import annotations

import json
import os
from pathlib import Path

from fastapi import APIRouter, HTTPException

from bcfl_ids.config import FOG_OF, RUNTIME_DIR

router = APIRouter(prefix="/api/zk")


def runs() -> dict[str, tuple[Path, dict]]:
    root = Path(os.environ.get("BCFL_ZK_RUNS") or RUNTIME_DIR)
    found = {}
    for path in sorted(root.glob("*/outcome.json"), key=lambda p: p.stat().st_mtime, reverse=True):
        try:
            outcome = json.loads(path.read_text())
            if outcome.get("zk"):
                found[path.parent.name] = (path.parent, outcome)
        except (OSError, ValueError, AttributeError):
            continue   # half-written or not one of ours
    return found


def _run(name: str) -> tuple[Path, dict]:
    found = runs().get(name)   # only names that were listed: a name is never turned into a path
    if found is None:
        raise HTTPException(404, "No such saved proof run")
    return found


def _status(field: dict | None) -> dict:
    field = field or {}
    return {"proved": bool(field.get("proved")), "size_ok": field.get("size_ok"), "direction_ok": field.get("direction_ok"),
            "why_not": "" if field.get("proved") else field.get("reason", "no valid proof")}


@router.get("/runs")
def list_runs() -> list[dict]:
    return [{"id": name, "defence": o["config"]["defence"], "mode": o["zk"].get("layout", "chunks"), "enforce": o["zk"].get("enforce", "off"),
             "rounds": o["config"]["rounds"], "chain": bool(o["chain"])} for name, (_, o) in runs().items()]


@router.get("/runs/{name}")
def get_run(name: str) -> dict:
    _, outcome = _run(name)
    fog = outcome["config"]["defence"] == "fog"
    rows = [{"round": r["round"], "client": r["client"], "fog": FOG_OF[r["client"]] if fog else None, "gate_passed": r["gate_passed"],
             "included": r["included"], **_status(r.get("zk"))} for r in outcome["records"]]
    return {"id": name, "defence": outcome["config"]["defence"], "mode": outcome["zk"].get("layout", "chunks"),
            "enforce": outcome["zk"].get("enforce", "off"), "chain": bool(outcome["chain"]), "gas": outcome["zk"].get("gas", 0),
            "receipts": bool(outcome["zk"].get("receipts")), "rows": rows}


@router.post("/runs/{name}/audit")
def audit(name: str) -> dict:
    run_dir, outcome = _run(name)
    from distributed.run import audit_run

    try:
        result = audit_run(run_dir, outcome)
    except Exception as exc:
        reason = "A run that used a chain can only be audited while that chain is still running." if outcome["chain"] else "The proof tools may not be built (zk/scripts/build.ps1)."
        raise HTTPException(409, f"This run could not be audited. {reason} ({type(exc).__name__}: {exc})") from exc
    checked = result["zk"]
    return {"valid": result["valid"] and result["records_match_ledger"], "key_set": checked.get("key_set"),
            "proofs_verified": checked["chunks_verified"], "updates_proved": checked["updates_proved"],
            "dropped": len(checked["published"]["dropped"]), "late": len(checked["published"]["late"]),
            "problems": [{k: p.get(k) for k in ("round", "client", "problem")} for p in result["problems"]][:20]}
