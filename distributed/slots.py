"""At most N devices at once may run the prover on one computer: each needs about 2 GB. A folder per slot is the lock."""
from __future__ import annotations

import contextlib
import os
import time
from pathlib import Path

STALE_SECONDS = 1800


@contextlib.contextmanager
def slot(run_dir: Path, slots: int):
    base = Path(run_dir) / "zk_slots"
    base.mkdir(parents=True, exist_ok=True)
    held = None
    while held is None:
        for i in range(slots):
            path = base / f"slot_{i}"
            try:
                path.mkdir()
                held = path
                break
            except FileExistsError:
                if time.time() - path.stat().st_mtime > STALE_SECONDS:   # left behind by a program that died
                    with contextlib.suppress(OSError):
                        path.rmdir()
        else:
            time.sleep(0.2)
    try:
        yield
    finally:
        with contextlib.suppress(OSError):
            held.rmdir()