# Adapted from horo-next (overlay/sonatype_check.py). Copyright (c) 2026 horo-next contributors.
# MIT License: see LICENSES/MIT-horo-next.txt.
"""Check a build's SBOM against Sonatype's vulnerability data.

    SONATYPE_GUIDE_TOKEN=... python overlay/sonatype_check.py <sbom.cdx.json> \\
        [--fail] [--notes FILE] [--json FILE]

audit.py checks OSV. An enterprise mirror running Sonatype Repository Firewall
judges by Sonatype's own data, which overlaps with OSV but is not the same —
this asks Sonatype directly, through Sonatype Guide's OSS Index-compatible
component-report API. Adapted from horo-next.

Checked: every Python component in the SBOM (all are core; dsmlang has no
extras) and dsmlang's ancestor, upstream's `sglang` at the same version — the
advisories Sonatype files against sglang are the ones a reviewer will ask about.
The components upstream compiled into the wheel (pkg:github/...) are not in
the OSS Index API; they are listed for Sonatype Lifecycle, which reads the
SBOM itself. Components are sent as purls only; nothing else leaves the build.

Needs a Sonatype Guide personal access token (guide.sonatype.com → Settings →
Personal Access Tokens) in SONATYPE_GUIDE_TOKEN. Without one the check cannot
run, and says so: it does not pass by default.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import sonatype  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("sbom", type=Path)
    ap.add_argument("--fail", action="store_true", help="exit non-zero on any finding")
    ap.add_argument("--notes", type=Path)
    ap.add_argument("--json", type=Path, help="append to this audit report (audit.py's format)")
    ap.add_argument("--waivers", type=Path, default=Path(__file__).resolve().parent / "sonatype-waivers.json",
                    help="reviewed advisories that do not hold a release (exact purl and id)")
    a = ap.parse_args()

    if not sonatype.available():
        sys.exit("[sonatype] SONATYPE_GUIDE_TOKEN is not set — the Sonatype check did not run.")

    bom = json.loads(a.sbom.read_text(encoding="utf-8"))
    comps = bom.get("components", [])
    purls = sorted({c["purl"] for c in comps if c.get("purl", "").startswith("pkg:pypi/")})
    ancestors = [x["purl"] for x in bom["metadata"]["component"]["pedigree"]["ancestors"]]
    not_checked = sorted(c.get("purl", c["bom-ref"]) for c in comps
                         if not c.get("purl", "").startswith("pkg:pypi/"))
    results = sonatype.report(purls + ancestors)

    findings = []
    for purl, vulns in results.items():
        for v in vulns:
            findings.append({"purl": purl, "id": v.get("id"), "cve": v.get("cve") or v.get("id"),
                             "title": v.get("title", ""), "cvss": v.get("cvssScore"),
                             "reference": v.get("reference"),
                             "ancestor": purl in ancestors})
    # Waivers: one reviewed advisory on one exact version each. A component
    # Sonatype did not answer for (NOT-RETURNED) can never be waived.
    waivers = load_waivers(a.waivers)
    used = set()
    for f in findings:
        if f["id"] == sonatype.NOT_RETURNED["id"]:
            continue
        for wid in {f["id"], f["cve"]}:
            k = (sonatype._key(f["purl"]), str(wid).upper())
            if k in waivers:
                f["waived"] = waivers[k]
                used.add(k)
                break
    held = [f for f in findings if "waived" not in f]
    stale = sorted(set(waivers) - used)
    lines = [f"Sonatype (OSS Index API): {len(purls)} Python components + upstream {', '.join(ancestors)}, "
             f"{len({f['purl'] for f in findings})} with known advisories, "
             f"{len(findings) - len(held)} advisories waived after review, {len(held)} not waived"]
    for f in sorted(findings, key=lambda x: (x["purl"], x["cve"])):
        tag = f"waived ({f['waived']['status']})" if "waived" in f else "NOT WAIVED"
        lines.append(f"  - [{tag}] {f['purl']}: {f['cve']} (CVSS {f['cvss']}) {f['title'][:90]}")
    for purl, wid in stale:
        lines.append(f"  - [stale waiver] {purl} {wid}: no longer reported; remove it from {a.waivers.name}")
    lines.append(f"  Not in the OSS Index API (import the SBOM into Lifecycle): {len(not_checked)} "
                 "components upstream compiled or vendored into the wheel")
    print("\n".join(lines))
    if a.notes:
        with a.notes.open("a", encoding="utf-8") as fh:
            fh.write("\n" + "\n".join(lines) + "\n")
    if a.json:
        data = json.loads(a.json.read_text(encoding="utf-8")) if a.json.is_file() else {"audits": []}
        data["audits"].append({
            "label": "Sonatype, SBOM components",
            "source": a.sbom.name,
            "checked_at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
            "database": "Sonatype (OSS Index-compatible API, Sonatype Guide)",
            "target": {"os": "Linux", "python": "3.12", "implementation": "CPython"},
            "packages": [{"purl": p} for p in purls + ancestors],
            "not_checked": not_checked,
            "advisories": findings,
            "waivers_file": a.waivers.name,
            "stale_waivers": [f"{p} {w}" for p, w in stale],
            "result": "fail" if held else "pass",
        })
        a.json.write_text(json.dumps(data, indent=1) + "\n", encoding="utf-8")
    if held and a.fail:
        sys.exit(f"[sonatype] {len(held)} advisory(ies) in Sonatype's data not waived — release held")
    return 0


def load_waivers(path: Path) -> dict:
    """{(purl key, ID): waiver}. A malformed file stops the check."""
    if not path.is_file():
        return {}
    out = {}
    for w in json.loads(path.read_text(encoding="utf-8"))["waivers"]:
        if not (w.get("purl", "").count("@") == 1 and w.get("id") and w.get("reason")
                and w.get("status") in {"fixed", "not_affected", "accepted"}):
            sys.exit(f"[sonatype] malformed waiver in {path.name}: {w!r}")
        k = (sonatype._key(w["purl"]), w["id"].upper())
        if k in out:
            sys.exit(f"[sonatype] duplicate waiver in {path.name}: {w['purl']} {w['id']}")
        out[k] = w
    return out


if __name__ == "__main__":
    sys.exit(main())
