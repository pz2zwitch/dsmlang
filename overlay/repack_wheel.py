"""Pack an overlaid tree back into a wheel named dsmlang.

    python overlay/repack_wheel.py <tree> <fetch.json> <out-dir> [<dsmlang-version>]

Renames sglang-X.Y.Z.dist-info to dsmlang-<dsmlang-version>.dist-info (default
X.Y.Z; see metadata.upstream_version), adds dsmlang's
modification notice next to upstream's LICENSE (Apache-2.0 §4(b)), rewrites
RECORD with fresh hashes, and zips with sorted entries and a fixed timestamp
so the same input gives the same bytes. The platform tags are upstream's: the
compiled extensions inside are unchanged.
"""
from __future__ import annotations

import base64
import csv
import hashlib
import io
import json
import shutil
import sys
import zipfile
from pathlib import Path

import metadata

HERE = Path(__file__).resolve().parent
ROOT = Path(sys.argv[1]).resolve()
fetch = json.loads(Path(sys.argv[2]).read_text(encoding="utf-8"))
out_dir = Path(sys.argv[3]).resolve()

DIST_NAME = "dsmlang"
upstream = fetch["version"]
version = sys.argv[4] if len(sys.argv) > 4 else upstream
try:
    if metadata.upstream_version(version) != upstream:
        sys.exit(f"[repack] FAIL dsmlang {version} is not built from sglang {upstream}")
except ValueError as e:
    sys.exit(f"[repack] FAIL {e}")
# sglang-1.0.0-cp312-cp312-manylinux_2_34_x86_64.whl -> cp312-cp312-manylinux_2_34_x86_64
tags = fetch["filename"].removesuffix(".whl").split("-", 2)[2]

src_info = ROOT / f"sglang-{upstream}.dist-info"
dst_info = ROOT / f"{DIST_NAME}-{version}.dist-info"
if src_info.exists():
    if dst_info.exists():
        sys.exit(f"[repack] FAIL both {src_info.name} and {dst_info.name} exist")
    src_info.rename(dst_info)
if not dst_info.exists():
    sys.exit(f"[repack] FAIL {dst_info.name} missing")
_meta_headers = (dst_info / "METADATA").read_text(encoding="utf-8").partition("\n\n")[0].splitlines()
if "Name: dsmlang" not in _meta_headers:
    sys.exit("[repack] FAIL METADATA was not overlaid (Name is not dsmlang)")
if f"Version: {version}" not in _meta_headers:
    sys.exit(f"[repack] FAIL METADATA Version is not {version}")

(dst_info / "licenses").mkdir(exist_ok=True)
shutil.copy(HERE.parent / "NOTICE", dst_info / "licenses" / "NOTICE")
# Declare every license file in METADATA (License-File, relative to licenses/),
# so tools that read metadata rather than the archive find them.
meta = dst_info / "METADATA"
headers, sep, body = meta.read_text(encoding="utf-8").partition("\n\n")
declared = {l.split(": ", 1)[1] for l in headers.splitlines() if l.startswith("License-File: ")}
extra = sorted(p.name for p in (dst_info / "licenses").iterdir() if p.is_file() and p.name not in declared)
if extra:
    meta.write_text(headers + "".join(f"\nLicense-File: {n}" for n in extra) + sep + body, encoding="utf-8")
for required in ("LICENSE", "NOTICE", "THIRD_PARTY_LICENSES"):
    if not (dst_info / "licenses" / required).is_file():
        sys.exit(f"[repack] FAIL licenses/{required} missing")


def record_hash(data: bytes) -> str:
    return "sha256=" + base64.urlsafe_b64encode(hashlib.sha256(data).digest()).rstrip(b"=").decode()


# The WHEEL file's Tag lines must name the same platform as the file name
# (pip and PyPI read both); a source build starts out as linux_x86_64.
wheel_meta = dst_info / "WHEEL"
lines = wheel_meta.read_text(encoding="utf-8").splitlines()
tag_lines = [l for l in lines if l.startswith("Tag: ")]
if len(tag_lines) != 1:
    sys.exit(f"[repack] FAIL expected one Tag line in WHEEL, found {len(tag_lines)}")
wheel_meta.write_text("\n".join(f"Tag: {tags}" if l.startswith("Tag: ") else l for l in lines) + "\n",
                      encoding="utf-8")

record = ROOT / dst_info.name / "RECORD"
# RECORD goes last, as the wheel spec recommends; it lists itself without a hash.
files = sorted(p for p in ROOT.rglob("*")
               if p.is_file() and "__pycache__" not in p.parts and p != record)
# RECORD is CSV: SGLang ships MoE tuning configs named "E=1,N=14336,...json",
# whose paths must be quoted or pip reads the hash from the wrong column.
buf = io.StringIO()
w = csv.writer(buf, lineterminator="\n")
for p in files:
    data = p.read_bytes()
    w.writerow([p.relative_to(ROOT).as_posix(), record_hash(data), len(data)])
w.writerow([record.relative_to(ROOT).as_posix(), "", ""])
record.write_text(buf.getvalue(), encoding="utf-8")

out_dir.mkdir(parents=True, exist_ok=True)
wheel = out_dir / f"{DIST_NAME}-{version}-{tags}.whl"
with zipfile.ZipFile(wheel, "w", compression=zipfile.ZIP_DEFLATED) as z:
    for p in files + [record]:
        rel = p.relative_to(ROOT).as_posix()
        info = zipfile.ZipInfo(rel, date_time=(1980, 1, 1, 0, 0, 0))
        info.external_attr = (0o755 if p.suffix == ".so" else 0o644) << 16
        info.compress_type = zipfile.ZIP_DEFLATED
        z.writestr(info, p.read_bytes())

digest = hashlib.sha256(wheel.read_bytes()).hexdigest()
print(f"[repack] ok   {wheel.name} sha256={digest}")
(out_dir / f"{wheel.name}.sha256").write_text(f"{digest}  {wheel.name}\n", encoding="utf-8")
