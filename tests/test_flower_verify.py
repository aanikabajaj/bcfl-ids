"""The Flower run with signing, a store and a re-check (bcfl_ids/flower_app.py --verify), over real gRPC."""
import socket
import subprocess
import sys

import pytest

from bcfl_ids import config as C


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _run(tmp_path, *extra: str) -> str:
    pytest.importorskip("flwr")
    if not (C.DEMO_DIR / "demo_data.npz").exists():
        pytest.skip("demo bundle not built")
    out = subprocess.run([sys.executable, "-m", "bcfl_ids.flower_app", "--rounds", "2", "--port", str(_free_port()), "--run-dir", str(tmp_path), *extra],
                         cwd=C.ROOT, capture_output=True, text=True, timeout=300)
    assert out.returncode == 0, out.stderr[-3000:]
    return out.stdout


def test_a_verified_flower_run_rechecks_clean(tmp_path):
    text = _run(tmp_path, "--verify")
    assert "re-check valid: True | records match the ledger: True | rounds: 2 | scale: matches | signatures: enforced" in text, text
    assert len(list((tmp_path / "published").glob("*.json"))) == 9


def test_without_verify_nothing_is_signed_or_stored(tmp_path):
    text = _run(tmp_path)
    assert "round 2: accepted" in text and "re-check" not in text
    assert not (tmp_path / "published").exists() and not (tmp_path / "store").exists()
