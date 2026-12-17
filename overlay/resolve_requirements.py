"""Resolve the overlaid wheel's Requires-Dist for the target, with hashes.

    python overlay/resolve_requirements.py <tree> <out-dir>

The target is fixed: Linux x86_64, CPython 3.12 (the Hopper hosts). Writes
<out-dir>/requirements.in (Requires-Dist as declared) and
<out-dir>/requirements-hashes.txt (every package pinned with its hashes, for
`pip install --require-hashes`) and <out-dir>/requirements.txt (the same pins
without hashes, which audit.py reads).

Uses uv (`DSMLANG_UV` may point at a specific one).
"""
from __future__ import annotations

import os
import shlex
import subprocess
import sys
from pathlib import Path

ROOT = Path(sys.argv[1]).resolve()
out = Path(sys.argv[2]).resolve()
out.mkdir(parents=True, exist_ok=True)

dist_info = [p for p in ROOT.glob("*.dist-info") if p.is_dir()]
if len(dist_info) != 1:
    sys.exit(f"[resolve] FAIL expected one dist-info in {ROOT}, found {len(dist_info)}")
headers = (dist_info[0] / "METADATA").read_text(encoding="utf-8").partition("\n\n")[0]
reqs = [l.split(": ", 1)[1] for l in headers.splitlines() if l.startswith("Requires-Dist: ")]

req_in = out / "requirements.in"
req_in.write_text("\n".join(reqs) + "\n", encoding="utf-8")

uv = shlex.split(os.environ.get("DSMLANG_UV", "uv"))
lock = out / "requirements-hashes.txt"
# `uv pip compile -o` keeps the pins already in its output file; a lock left
# by an earlier run would silently hold back versions (and their fixes).
lock.unlink(missing_ok=True)
cmd = uv + ["pip", "compile", "-q", str(req_in), "--python-version", "3.12",
            "--python-platform", "x86_64-manylinux_2_34", "--generate-hashes",
            "--no-header", "--no-annotate", "-o", str(lock)]
print("[resolve] " + " ".join(cmd))
subprocess.run(cmd, check=True)
pins = [l.rstrip(" \\") for l in lock.read_text(encoding="utf-8").splitlines()
        if "==" in l and not l.startswith((" ", "#"))]
# The same pins without hashes, one per line: what audit.py and people read.
(out / "requirements.txt").write_text("\n".join(pins) + "\n", encoding="utf-8")
print(f"[resolve] ok   {len(pins)} packages pinned in {lock.name} and requirements.txt")
