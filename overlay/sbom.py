"""Software bill of materials for a dsmlang build.

    python overlay/sbom.py generate <tree> <fetch.json> <requirements.txt> [--dist-version X.Y.Z[.N]]
    python overlay/sbom.py release-copy <wheel> <tree-sbom> --out <file>

Security review systems (Sonatype,
Dependency-Track, Black Duck) identify a package's contents by component
coordinates. For the Python dependencies the wheel metadata is enough. It is
not for the one compiled extension dsmlang keeps from upstream's wheel, the
radix tree (sglang/srt/mem_cache/rust_tree_core/mem_cache*.so): it statically
links Rust crates and carries no `cargo auditable` record, so a scanner sees
an unidentified binary. Those crates are listed here with the exact versions
compiled in (RUST_CRATES, read from the binary), and their license texts go
into licenses/THIRD_PARTY_LICENSES, taken from the published crate files.

`generate` (before repack) writes CycloneDX 1.5 to
<tree>/<dist-info>/sboms/dsmlang.cdx.json, so the wheel carries it (PEP 770).
pedigree.ancestors is upstream's wheel with its SHA-256; pedigree.patches is
first the Qwen4 backport (type "backport", one entry per upstream pull
request it resolves) and then the complete diff of the result against
upstream's wheel (type "unofficial"). `release-copy` (after repack) writes the
copy for the release page, which can also carry the finished wheel's hash.
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import datetime as dt
import difflib
import hashlib
import io
import json
import re
import sys
import tarfile
import urllib.request
import uuid
import zipfile
from pathlib import Path

import metadata

HERE = Path(__file__).resolve().parent
UPSTREAM = "https://github.com/sgl-project/sglang"
SBOM_NAME = "dsmlang.cdx.json"
UA = {"User-Agent": "dsmlang-sbom (overlay/sbom.py)"}  # crates.io requires one

# Crates compiled into mem_cache*.so, as the binary names them (its embedded
# ~/.cargo/registry paths). Rechecked on every build: see check_crates().
RUST_CRATES = {
    "bzip2-sys": "0.1.13+1.0.8",
    "hashbrown": "0.16.1",
    "once_cell": "1.21.4",
    "pyo3": "0.29.2",
    "pyo3-ffi": "0.29.2",
    "tch": "0.24.0",
}
RUST_SO_GLOB = "sglang/srt/mem_cache/rust_tree_core/mem_cache*.so"


def die(msg: str) -> None:
    sys.exit(f"[sbom] FAIL {msg}")


def fetch(url: str) -> bytes:
    with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=60) as r:
        return r.read()


# ── Python dependencies ─────────────────────────────────────────────────────
def pypi_license(name: str, version: str) -> list[dict]:
    try:
        info = json.loads(fetch(f"https://pypi.org/pypi/{name}/{version}/json"))["info"]
    except OSError:
        return []
    if info.get("license_expression"):
        return [{"expression": info["license_expression"]}]
    lic = (info.get("license") or "").strip()
    if lic and len(lic) <= 80 and "\n" not in lic:
        return [{"license": {"name": lic}}]
    names = [c.split(" :: ")[-1] for c in info.get("classifiers", []) if c.startswith("License :: ")]
    return [{"license": {"name": n}} for n in names]


def python_components(requirements: Path) -> list[dict]:
    pins = []
    for line in requirements.read_text(encoding="utf-8").splitlines():
        m = re.match(r"^([A-Za-z0-9_.\-]+)==(\S+)$", line.strip())
        if m:
            pins.append((re.sub(r"[-_.]+", "-", m.group(1)).lower(), m.group(2)))
    if not pins:
        die(f"{requirements}: no pins")
    with cf.ThreadPoolExecutor(16) as pool:
        lics = list(pool.map(lambda p: pypi_license(*p), pins))
    return [{"type": "library", "bom-ref": f"pkg:pypi/{n}@{v}", "name": n, "version": v,
             "purl": f"pkg:pypi/{n}@{v}", "scope": "required", "licenses": lic}
            for (n, v), lic in zip(pins, lics)]


# ── Rust crates inside the kept extension ───────────────────────────────────
def check_crates(tree: Path) -> Path:
    sos = list(tree.glob(RUST_SO_GLOB))
    if len(sos) != 1:
        die(f"expected one {RUST_SO_GLOB}, found {len(sos)}")
    data = sos[0].read_bytes()
    found = set(re.findall(rb"(?:registry/src/[^/]+/|/crates/)([A-Za-z0-9_-]+?)-(\d+\.\d+\.\d+[A-Za-z0-9.+-]*)/",
                           data))
    found = {(n.decode(), v.decode()) for n, v in found}
    expected = set(RUST_CRATES.items())
    if found != expected:
        die(f"{sos[0].name}: crates in the binary {sorted(found)} != RUST_CRATES {sorted(expected)}; "
            "update RUST_CRATES (and review the new ones)")
    return sos[0]


def crate_component(name: str, version: str) -> tuple[dict, str]:
    meta = json.loads(fetch(f"https://crates.io/api/v1/crates/{name}/{version}"))["version"]
    crate = fetch(f"https://static.crates.io/crates/{name}/{name}-{version}.crate")
    digest = hashlib.sha256(crate).hexdigest()
    if meta.get("checksum") and meta["checksum"] != digest:
        die(f"{name}-{version}.crate: sha256 {digest} != crates.io's {meta['checksum']}")
    texts = []
    with tarfile.open(fileobj=io.BytesIO(crate), mode="r:gz") as t:
        for m in sorted(t.getmembers(), key=lambda m: m.name):
            base = m.name.rsplit("/", 1)[-1].upper()
            if m.isfile() and (base.startswith(("LICENSE", "LICENCE", "COPYING", "NOTICE"))):
                rel = m.name.split("/", 1)[1] if "/" in m.name else m.name
                texts.append(f"--- {rel} ---\n" + t.extractfile(m).read().decode("utf-8", "replace"))
    if not texts:
        die(f"{name}-{version}.crate: no license file")
    purl = f"pkg:cargo/{name}@{version}"
    comp = {"type": "library", "bom-ref": purl, "name": name, "version": version, "purl": purl,
            "scope": "required", "licenses": [{"expression": meta["license"].replace("/", " OR ")}],
            "hashes": [{"alg": "SHA-256", "content": digest}],
            "properties": [{"name": "dsmlang:linked-into", "value": RUST_SO_GLOB.replace("*", "")}],
            "description": "Rust crate statically linked into upstream's mem_cache extension"}
    header = f"{'=' * 78}\n{name} {version} ({meta['license']}) — {comp['description']}\n{'=' * 78}\n"
    return comp, header + "\n".join(texts)


# ── the backport and the overlay, as patches against upstream's wheel ───────
def backport_patches(version: str) -> list[dict]:
    pdir = HERE / "patches" / f"sglang-{version}-qwen4"
    series = [l.strip() for l in (pdir / "series").read_text().splitlines() if l.strip()]
    out = []
    for name in series:
        text = (pdir / name).read_text(encoding="utf-8")
        subject = re.search(r"^Subject: (?:\[PATCH[^\]]*\] )?(.+)$", text, re.M).group(1)
        prs = re.findall(r"\(#(\d+)\)", subject)
        patch = {"type": "backport" if prs else "unofficial",
                 "diff": {"text": {"contentType": "text/x-diff", "content": text}}}
        if prs:
            patch["resolves"] = [{"type": "enhancement", "id": f"sglang#{n}", "name": subject,
                                  "source": {"name": "GitHub", "url": f"{UPSTREAM}/pull/{n}"}}
                                 for n in prs]
        out.append(patch)
    return out


def overlay_diff(tree: Path, upstream_wheel: Path) -> tuple[str, list[str], list[str]]:
    out, changed, deleted = [], [], []
    with zipfile.ZipFile(upstream_wheel) as z:
        names = sorted(n for n in z.namelist() if n.startswith("sglang/"))
        for name in names:
            p = tree / name
            if not name.endswith(".py"):
                if not p.exists():
                    deleted.append(name)
                continue
            old = z.read(name).decode("utf-8")
            new = p.read_bytes().decode("utf-8") if p.exists() else ""
            if old == new:
                continue
            if not p.exists():
                deleted.append(name)
                continue  # listed, not diffed: a deletion's diff is the whole file
            changed.append(name)
            out += difflib.unified_diff(old.splitlines(keepends=True), new.splitlines(keepends=True),
                                        f"a/{name}", f"b/{name}")
        added = sorted(p.relative_to(tree).as_posix() for p in (tree / "sglang").rglob("*.py")
                       if "__pycache__" not in p.parts and p.relative_to(tree).as_posix() not in names)
        for name in added:
            new = (tree / name).read_text(encoding="utf-8")
            changed.append(name)
            out += difflib.unified_diff([], new.splitlines(keepends=True), "/dev/null", f"b/{name}")
    if deleted:
        out.append("# Deleted from upstream's wheel:\n" + "".join(f"#   {n}\n" for n in deleted))
    return "".join(out), changed, deleted


def generate(a) -> int:
    tree = a.tree.resolve()
    fetched = json.loads(a.fetch.read_text(encoding="utf-8"))
    version, tag = fetched["version"], f"v{fetched['version']}"
    dist_version = a.dist_version or version
    if metadata.upstream_version(dist_version) != version:
        die(f"dsmlang {dist_version} is not built from sglang {version}")
    upstream_wheel = a.fetch.resolve().parent / "wheel" / fetched["filename"]
    infos = [p for p in tree.glob("*.dist-info") if p.is_dir()]
    if len(infos) != 1:
        die(f"expected one dist-info in {tree}")

    check_crates(tree)
    py = python_components(a.requirements)
    with cf.ThreadPoolExecutor(8) as pool:
        crates = list(pool.map(lambda kv: crate_component(*kv), sorted(RUST_CRATES.items())))
    rust = [c for c, _ in crates]
    diff, changed, deleted = overlay_diff(tree, upstream_wheel)
    if not changed:
        die("the tree is identical to the unmodified wheel: was the overlay applied?")

    this = f"pkg:pypi/dsmlang@{dist_version}"
    upstream_purl = f"pkg:pypi/sglang@{version}"
    notes = ("Upstream's wheel with the Qwen4 support backported from upstream's main branch "
             "(pedigree.patches entries of type 'backport', one per patch) and Python-only "
             "hardening: pickle removed from inter-process messages, serialized custom logit "
             "processors, gRPC, the Rust HTTP server and audio endpoints removed, "
             "trust_remote_code limited to the reviewed Qwen4 files, models reduced to Qwen4, "
             "dependencies reduced. Four of upstream's five Rust extensions are deleted; the "
             f"radix-tree extension is upstream's, unchanged. {len(changed)} files changed or added, "
             f"{len(deleted)} deleted against upstream's wheel; the last entry in pedigree.patches "
             "is the complete diff.")
    bom = {
        "bomFormat": "CycloneDX", "specVersion": "1.5", "version": 1,
        "serialNumber": f"urn:uuid:{uuid.uuid4()}",
        "metadata": {
            "timestamp": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
            "tools": {"components": [{"type": "application", "name": "dsmlang overlay/sbom.py"}]},
            "component": {
                "type": "application", "bom-ref": this, "name": "dsmlang", "version": dist_version,
                "purl": this,
                "description": "Unofficial hardened, reduced redistribution of SGLang (sgl-project/sglang) "
                               "for Qwen4 vision-language serving",
                "licenses": [{"expression": "Apache-2.0"}],
                "externalReferences": [{"type": "website", "url": UPSTREAM}],
                "pedigree": {
                    "ancestors": [{
                        "type": "application", "bom-ref": upstream_purl, "name": "sglang",
                        "version": version, "purl": upstream_purl,
                        "licenses": [{"expression": "Apache-2.0"}],
                        "hashes": [{"alg": "SHA-256", "content": fetched["sha256"]}],
                        "externalReferences": [{"type": "distribution", "url": fetched["url"]},
                                               {"type": "vcs", "url": f"{UPSTREAM}/tree/{tag}"}],
                    }],
                    "patches": backport_patches(version) + [{
                        "type": "unofficial",
                        "diff": {"text": {"contentType": "text/x-diff", "content": diff}},
                    }],
                    "notes": notes,
                },
                "properties": [{"name": "dsmlang:upstream-tag", "value": tag},
                               {"name": "dsmlang:upstream-wheel", "value": fetched["filename"]},
                               {"name": "dsmlang:cooldown-overridden",
                                "value": str(fetched["cooldown_overridden"]).lower()}],
            },
        },
        "components": py + rust,
        "dependencies": [{"ref": this, "dependsOn": sorted(c["bom-ref"] for c in py + rust)}],
    }
    out = infos[0] / "sboms" / SBOM_NAME
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(bom, indent=1) + "\n", encoding="utf-8")
    (infos[0] / "licenses").mkdir(exist_ok=True)
    (infos[0] / "licenses" / "THIRD_PARTY_LICENSES").write_text(
        "Third-party code compiled into upstream's sglang/srt/mem_cache/rust_tree_core extension,\n"
        "shipped unchanged in dsmlang. License files as published in each crate on crates.io.\n\n"
        + "\n\n".join(t for _, t in crates) + "\n", encoding="utf-8")
    unlicensed = [c["name"] for c in py if not c["licenses"]]
    print(f"[sbom] {len(py)} Python components, {len(rust)} Rust crates in the kept extension")
    print(f"[sbom] patches: {len(bom['metadata']['component']['pedigree']['patches']) - 1} backport, "
          f"overlay diff {len(changed)} changed/added, {len(deleted)} deleted")
    if unlicensed:
        print(f"[sbom] note {len(unlicensed)} Python components declare no license on PyPI: {unlicensed}")
    print(f"[sbom] wrote {out.relative_to(tree)} and licenses/THIRD_PARTY_LICENSES")
    return 0


def release_copy(a) -> int:
    # The copy inside the wheel cannot carry the wheel's own hash.
    bom = json.loads(a.sbom.read_text(encoding="utf-8"))
    with zipfile.ZipFile(a.wheel) as z:
        inside = [n for n in z.namelist() if n.endswith(f".dist-info/sboms/{SBOM_NAME}")]
        if len(inside) != 1 or json.loads(z.read(inside[0]))["serialNumber"] != bom["serialNumber"]:
            die(f"{a.wheel.name} does not embed this SBOM")
    bom["metadata"]["component"]["hashes"] = [
        {"alg": "SHA-256", "content": hashlib.sha256(a.wheel.read_bytes()).hexdigest()}]
    a.out.write_text(json.dumps(bom, indent=1) + "\n", encoding="utf-8")
    print(f"[sbom] release copy {a.out.name} (embedded at {inside[0]})")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("generate")
    g.add_argument("tree", type=Path)
    g.add_argument("fetch", type=Path)
    g.add_argument("requirements", type=Path)
    g.add_argument("--dist-version", help="dsmlang's version, X.Y.Z (default: upstream's) or X.Y.Z.N")
    r = sub.add_parser("release-copy")
    r.add_argument("wheel", type=Path)
    r.add_argument("sbom", type=Path)
    r.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    return {"generate": generate, "release-copy": release_copy}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
