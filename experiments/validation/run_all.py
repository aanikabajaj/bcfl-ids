"""Repeat the validation runs, three at a time. Usage: python -m experiments.validation.run_all <variants|false_alarms|adaptive|copy_check>"""
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

SEEDS = ("101", "102", "103")
FIRST_SCREEN = ("base", "rounds60", "epochs3", "wide", "decay", "sqrtw", "now", "nojit", "data15", "central", "ple8", "ple16", "fedavg",
                "trim1", "ple8+rounds60", "rounds60+decay", "rounds60+mom", "mom", "rounds60+decay+mom", "rounds60+fedavg",
                "rounds60+decay+data15", "ple16+mom", "ple16+fedavg")
JOBS = {
    "variants": [(v, "101") for v in FIRST_SCREEN] + [(v, s) for s in SEEDS[1:] for v in ("base", "ple16", "ple16+mom")],
    "false_alarms": [(b, a, s, "median") for s in SEEDS for a in ("none", "label_flip") for b in ("0", "4", "8", "16")]
    + [(b, a, s, "fourth") for s in SEEDS for a in ("none", "label_flip") for b in ("0", "4", "8")],
    "adaptive": [(v, a, s) for s in SEEDS for v in ("base", "cos0.2", "cos0.3", "median", "vote1.0", "vote1.1", "vote1.5") for a in ("none", "adaptive_gate")],
    "copy_check": [(v, m, s) for s in SEEDS for m in ("none", "same", "fresh", "fixed") for v in ("base", "clone")],
}


def main() -> None:
    name = sys.argv[1]
    env = dict(os.environ, OMP_NUM_THREADS="2")

    def run(job):
        p = subprocess.run([sys.executable, "-m", f"experiments.validation.{name}", *job], env=env, capture_output=True, text=True)
        print(p.stdout.strip() or f"{job} FAILED: {p.stderr[-800:]}", flush=True)

    with ThreadPoolExecutor(3) as pool:
        list(pool.map(run, JOBS[name]))


if __name__ == "__main__":
    main()
