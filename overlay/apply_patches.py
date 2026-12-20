"""Apply the Qwen4 backport (overlay/patches/sglang-<version>-qwen4) to an unpacked wheel.

    python overlay/apply_patches.py <tree> <version>

The patches are `git format-patch` output against upstream's repository
(paths python/sglang/... and test/...). Only python/sglang/ is in the wheel;
test files are skipped. Each patch is checked first, then applied, in the
order of `series`, and the patch files must match SHA256SUMS. Any failure
stops the build. Needs git (only `git apply`; no repository).
"""
from __future__ import annotations

import hashlib
import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = Path(sys.argv[1]).resolve()
version = sys.argv[2]
pdir = HERE / "patches" / f"sglang-{version}-qwen4"
if not pdir.is_dir():
    sys.exit(f"[patches] FAIL no patch series for sglang {version} ({pdir})")

sums = dict(reversed(l.split(None, 1)) for l in (pdir / "SHA256SUMS").read_text().splitlines() if l.strip())
series = [l.strip() for l in (pdir / "series").read_text().splitlines() if l.strip()]
if sorted(series) != sorted(sums):
    sys.exit("[patches] FAIL series and SHA256SUMS list different files")
for name in series:
    digest = hashlib.sha256((pdir / name).read_bytes()).hexdigest()
    if digest != sums[name]:
        sys.exit(f"[patches] FAIL {name}: sha256 {digest} != SHA256SUMS")

# -p2 strips "a/python/"; --include then matches what is left ("sglang/...").
args = ["git", "apply", "-p2", "--include=sglang/*", "--whitespace=nowarn"]
# Inside a git work tree (this repository, when the tree is under build/),
# git apply resolves paths against that repository and skips the tree's files.
# Stop repository discovery at the tree's parent so it patches the tree alone.
ENV = {**os.environ, "GIT_CEILING_DIRECTORIES": str(ROOT.parent)}
for name in series:
    patch = str(pdir / name)
    for extra in (["--check"], []):
        r = subprocess.run(args + extra + [patch], cwd=ROOT, env=ENV, capture_output=True, text=True)
        if r.returncode:
            sys.exit(f"[patches] FAIL {name}{' (check)' if extra else ''}:\n{r.stderr}")
    # git apply silently skips everything if --include matched nothing.
    r = subprocess.run(args + ["--numstat", patch], cwd=ROOT, env=ENV, capture_output=True, text=True)
    if not r.stdout.strip():
        sys.exit(f"[patches] FAIL {name}: no file under sglang/ was applied")
    print(f"[patches] ok   {name}")
print(f"[patches] done ({len(series)} patches)")
