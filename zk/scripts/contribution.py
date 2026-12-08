"""The second setup contribution by another person.

    python zk/scripts/contribution.py package                       # make the folder to send, zk/build/to_send
    python zk/scripts/contribution.py check <folder> <hashes.txt>   # check what came back; changes nothing
    python zk/scripts/contribution.py install <folder> <hashes.txt> # check, then use the new keys

<folder> holds the returned chunks.zkey, single.zkey and align.zkey. <hashes.txt> holds the three lines the contributor sent
separately. After `install`, run the contract tests and the Python tests, and commit zk/keys/shared with the new verifiers."""
from __future__ import annotations

import re
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from bcfl_ids import zk  # noqa: E402

SNARK = ROOT / "zk" / "node_modules" / "snarkjs" / "build" / "cli.cjs"
PTAU = ROOT / "zk" / "build" / "public" / "powersOfTau28_hez_final_20.ptau"
TO_SEND = ROOT / "zk" / "build" / "to_send"


def snarkjs(*args) -> str:
    run = subprocess.run(["node", "--max-old-space-size=7168", str(SNARK), *map(str, args)], capture_output=True, text=True, encoding="utf-8", errors="replace")
    out = re.sub(r"\x1b\[[0-9;]*m", "", run.stdout + run.stderr)
    if run.returncode != 0:
        raise SystemExit(f"snarkjs {args[0]} {args[1]} failed:\n{out[-2000:]}")
    return out


def contributions(output: str) -> dict[int, str]:
    """{number: hash} as `snarkjs zkey verify` lists them: a header line, then the hash in groups of hex digits."""
    found, number = {}, None
    for line in output.splitlines():
        header = re.search(r"contribution #(\d+)", line)
        if header:
            number = int(header.group(1))
            found[number] = ""
            continue
        groups = re.fullmatch(r"(?:\[INFO\]\s*snarkJS:)?\s*((?:[0-9a-f]{8}\s*)+)", line)
        if number is not None and groups:
            found[number] += re.sub(r"\s", "", groups.group(1))
        else:
            number = None
    return found


def verify(layout: zk.Layout, key: Path) -> dict[int, str]:
    out = snarkjs("zkey", "verify", layout.prove_key.parent / "main.r1cs", PTAU, key)
    if "ZKey Ok!" not in out:
        raise SystemExit(f"{key} does not belong to the {layout.name} circuit and the public setup file")
    return contributions(out)


def check(folder: Path, hashes_file: Path) -> None:
    sent = dict(line.split() for line in hashes_file.read_text(encoding="utf-8-sig").splitlines() if line.strip())
    for name, layout in zk.LAYOUTS.items():
        ours, theirs = verify(layout, layout.prove_key), verify(layout, folder / f"{name}.zkey")
        if len(theirs) != len(ours) + 1 or any(theirs.get(n) != h for n, h in ours.items()):
            raise SystemExit(f"{name}: the returned key is not ours with exactly one contribution added")
        added = theirs[max(theirs)]
        if len(added) != 128 or sent.get(name, "").lower() != added:
            raise SystemExit(f"{name}: the added contribution's hash is not the one the contributor sent")
        print(f"{name}: ours plus one contribution, hash {added[:16]}... as sent", flush=True)


def export(layout: zk.Layout, key: Path, vkey: Path, verifier: Path) -> None:
    snarkjs("zkey", "export", "verificationkey", key, vkey)
    snarkjs("zkey", "export", "solidityverifier", key, verifier)
    text = verifier.read_text(encoding="utf-8")
    if layout.verifier_contract != "Groth16Verifier":
        text = text.replace("contract Groth16Verifier {", f"contract {layout.verifier_contract} {{   // renamed from Groth16Verifier so that it does not clash with NormVerifier.sol")
    verifier.write_text(text, encoding="utf-8", newline="\n")


def install(folder: Path, hashes_file: Path) -> None:
    check(folder, hashes_file)
    backup, kept = ROOT / "zk" / "build" / "before_contribution", ROOT / "zk" / "keys" / "shared"
    if backup.exists():
        raise SystemExit(f"{backup} exists: a contribution was already installed")
    kept.mkdir(parents=True, exist_ok=True)
    for name, layout in zk.LAYOUTS.items():
        (backup / name).mkdir(parents=True)
        shutil.copy2(layout.prove_key, backup / name / "key.zkey")
        shutil.copy2(layout.verify_key, backup / name / "vkey.json")
        shutil.copy2(folder / f"{name}.zkey", layout.prove_key)
        export(layout, layout.prove_key, layout.verify_key, ROOT / "blockchain" / "contracts" / f"{layout.verifier_file}.sol")
        shutil.copy2(layout.verify_key, kept / f"{name}.json")
    for args in ([], ["align"], ["single"]):
        subprocess.run([sys.executable, str(ROOT / "zk" / "scripts" / "make_fixture.py"), *args], cwd=ROOT, check=True, env={**__import__("os").environ, "PYTHONPATH": str(ROOT)})
    print("installed. Now run the contract tests and the Python tests.")


def package() -> None:
    TO_SEND.mkdir(parents=True, exist_ok=True)
    for name, layout in zk.LAYOUTS.items():
        shutil.copy2(layout.prove_key, TO_SEND / f"{name}.zkey")
    for source in (ROOT / "zk" / "contributor").iterdir():
        if source.is_file():
            shutil.copy2(source, TO_SEND / source.name)
    print(f"send this folder: {TO_SEND} ({sum(f.stat().st_size for f in TO_SEND.iterdir() if f.is_file()) / 2**20:.0f} MB)")


if __name__ == "__main__":
    command, rest = (sys.argv[1], sys.argv[2:]) if len(sys.argv) > 1 else ("", [])
    if command == "package" and not rest:
        package()
    elif command in ("check", "install") and len(rest) == 2:
        (check if command == "check" else install)(Path(rest[0]), Path(rest[1]))
    else:
        raise SystemExit(__doc__)
