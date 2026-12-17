"""Download one upstream SGLang wheel from PyPI, check it, and unpack it.

    python overlay/fetch_upstream.py <version> <out-dir> [--platform x86_64] [--allow-cooldown]

dsmlang is rebuilt from upstream's own wheel, never from source: the
compiled extension it keeps (the Rust radix-tree mem_cache) would otherwise
be ours to vouch for instead of upstream's; the CUDA kernels live in
separate upstream wheels (sglang-kernel, flashinfer). The overlay edits Python files only.

Checks, all fail closed:

* The SHA-256 PyPI publishes for the file must match what was downloaded.
* The release must be older than the cooldown (COOLDOWN_DAYS). A just-published
  release is where a compromised maintainer account shows up first (horo-next
  keeps the same rule). `--allow-cooldown` is for building and testing only and
  is recorded in fetch.json so a release cannot use it unnoticed.

Writes <out-dir>/wheel/<file>.whl, <out-dir>/tree/ (unpacked) and
<out-dir>/fetch.json (what was fetched, from where, with which hash).
"""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import sys
import urllib.request
import zipfile
from pathlib import Path

COOLDOWN_DAYS = 14

version = sys.argv[1]
out = Path(sys.argv[2]).resolve()
arch = sys.argv[sys.argv.index("--platform") + 1] if "--platform" in sys.argv else "x86_64"
allow_cooldown = "--allow-cooldown" in sys.argv


def die(msg: str) -> None:
    print(f"[fetch] FAIL {msg}")
    sys.exit(1)


with urllib.request.urlopen(f"https://pypi.org/pypi/sglang/{version}/json", timeout=60) as r:
    info = json.load(r)

files = [u for u in info["urls"]
         if u["packagetype"] == "bdist_wheel" and u["filename"].endswith(f"-cp312-cp312-manylinux_2_34_{arch}.whl")]
if len(files) != 1:
    die(f"expected one cp312 manylinux_2_34_{arch} wheel for sglang {version}, found {len(files)}")
f = files[0]
if f.get("yanked"):
    die(f"{f['filename']} is yanked: {f.get('yanked_reason')}")

uploaded = dt.datetime.fromisoformat(f["upload_time_iso_8601"].replace("Z", "+00:00"))
age = dt.datetime.now(dt.timezone.utc) - uploaded
in_cooldown = age < dt.timedelta(days=COOLDOWN_DAYS)
if in_cooldown and not allow_cooldown:
    die(f"sglang {version} was uploaded {age.days} day(s) ago; cooldown is {COOLDOWN_DAYS} days "
        f"(until {(uploaded + dt.timedelta(days=COOLDOWN_DAYS)).date()})")

wheel_dir = out / "wheel"
wheel_dir.mkdir(parents=True, exist_ok=True)
dest = wheel_dir / f["filename"]
if not dest.exists():
    print(f"[fetch] downloading {f['url']}")
    urllib.request.urlretrieve(f["url"], dest)

digest = hashlib.sha256(dest.read_bytes()).hexdigest()
if digest != f["digests"]["sha256"]:
    dest.unlink()
    die(f"{f['filename']}: sha256 {digest} != PyPI's {f['digests']['sha256']}")
print(f"[fetch] ok   {f['filename']} sha256={digest}")

tree = out / "tree"
if tree.exists():
    die(f"{tree} already exists; the overlay must start from a fresh unpack")
with zipfile.ZipFile(dest) as z:
    for name in z.namelist():
        # A wheel is a zip; refuse members that would land outside the tree.
        target = (tree / name).resolve()
        if not target.is_relative_to(tree.resolve()):
            die(f"{f['filename']}: member escapes the unpack directory: {name}")
    z.extractall(tree)

(out / "fetch.json").write_text(json.dumps({
    "project": "sglang",
    "version": version,
    "filename": f["filename"],
    "url": f["url"],
    "sha256": digest,
    "uploaded": f["upload_time_iso_8601"],
    "fetched": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
    "cooldown_days": COOLDOWN_DAYS,
    "cooldown_overridden": in_cooldown,
}, indent=2) + "\n", encoding="utf-8")
if in_cooldown:
    print(f"[fetch] WARN cooldown overridden ({age.days} day(s) old): not for release")
print(f"[fetch] ok   unpacked to {tree}")
