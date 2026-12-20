"""Rewrite upstream SGLang's core metadata (METADATA) into dsmlang's.

Name, summary and README change; Requires-Dist loses the removed
distributions (removed.py) and every extra, pillow loses its upper bound, and
the added requirements are appended. Checked by postcondition.
"""
from __future__ import annotations

import re

from removed import ADDED_REQUIREMENTS, DROP_UPPER_BOUND, REMOVED_DISTRIBUTIONS

DIST_NAME = "dsmlang"
SUMMARY = "Unofficial hardened, reduced redistribution of SGLang for Qwen4 vision-language serving on NVIDIA Hopper"
HOMEPAGE_NOTE = "Not affiliated with, endorsed by, or sponsored by the SGLang project."


# dsmlang X.Y.Z is built from sglang X.Y.Z; X.Y.Z.N (N >= 1) is a dsmlang fix
# on the same upstream release. No ".0": under PEP 440 X.Y.Z.0 == X.Y.Z.
DIST_VERSION_RE = re.compile(r"(?P<upstream>(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)\.(0|[1-9][0-9]*))(\.[1-9][0-9]*)?")


def upstream_version(dist_version: str) -> str:
    """The upstream sglang version a dsmlang version is built from; ValueError if malformed."""
    m = DIST_VERSION_RE.fullmatch(dist_version)
    if not m:
        raise ValueError(f"dsmlang version {dist_version!r} is not X.Y.Z or X.Y.Z.N (N >= 1)")
    return m.group("upstream")


def norm(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


def req_name(req: str) -> str:
    return norm(re.match(r"[A-Za-z0-9._-]+", req.strip()).group(0))


def requires_dist(text: str) -> list[str]:
    headers = text.partition("\n\n")[0]
    return [l.split(": ", 1)[1] for l in headers.splitlines() if l.startswith("Requires-Dist: ")]


def rewrite(text: str, expected_version: str, readme: str,
            dist_version: str | None = None) -> tuple[str, list[str], list[str]]:
    """Return (new METADATA, failures, notes).

    expected_version is upstream's (checked); dist_version is dsmlang's, which
    starts with it (defaults to it)."""
    dist_version = dist_version or expected_version
    if upstream_version(dist_version) != expected_version:
        return text, [f"METADATA Version: dsmlang {dist_version!r} is not built from sglang {expected_version!r}"], []
    headers, _, _body = text.partition("\n\n")
    lines = headers.splitlines()
    failures: list[str] = []
    notes: list[str] = []

    version = next((l.split(": ", 1)[1] for l in lines if l.startswith("Version: ")), None)
    if version != expected_version:
        return text, [f"METADATA Version {version!r} != expected {expected_version!r}"], notes

    out: list[str] = []
    dropped: list[str] = []
    capped = []
    in_license = False
    for line in lines:
        # Upstream puts the whole Apache-2.0 text in the multi-line License
        # field; Metadata 2.4 says it with an SPDX License-Expression.
        if line.startswith("License: "):
            in_license = True
            out.append("License-Expression: Apache-2.0")
            continue
        if in_license and line.startswith(" " * 8):
            continue
        in_license = False
        if line.startswith("License-Expression: "):
            failures.append(f"METADATA: upstream now sets {line!r}; review the License rewrite")
        elif line.startswith("Name: "):
            out.append(f"Name: {DIST_NAME}")
        elif line.startswith("Version: "):
            out.append(f"Version: {dist_version}")
        elif line.startswith("Summary: "):
            out.append(f"Summary: {SUMMARY}")
        elif line.startswith(("Description-Content-Type: ", "Project-URL: ", "Home-page: ")):
            continue  # dsmlang's own README follows; upstream's URLs are not ours
        elif line.startswith("Classifier: License :: "):
            continue  # PEP 639: not alongside License-Expression
        elif line.startswith("Provides-Extra: "):
            continue  # no extras: each would be another dependency set to review
        elif line.startswith("Requires-Dist: "):
            req = line.split(": ", 1)[1]
            name = req_name(req)
            if "extra ==" in req or name in REMOVED_DISTRIBUTIONS:
                dropped.append(req)
                continue
            if name in DROP_UPPER_BOUND:
                spec, sep, marker = req.partition(";")
                head = re.match(r"[A-Za-z0-9._-]+(\[[^\]]*\])?", spec).group(0)
                parts = [p.strip() for p in spec[len(head):].split(",") if p.strip()]
                kept_parts = [p for p in parts if not p.startswith("<")]
                if kept_parts == parts:
                    notes.append(f"{name}: no upper bound to drop any more ({req!r})")
                req = head + ",".join(kept_parts) + (sep + marker if sep else "")
                capped.append(name)
            out.append(f"Requires-Dist: {req}")
        else:
            out.append(line)
    last_req = max(i for i, l in enumerate(out) if l.startswith("Requires-Dist: "))
    out[last_req + 1:last_req + 1] = [f"Requires-Dist: {r}" for r in ADDED_REQUIREMENTS]
    out.append("Description-Content-Type: text/markdown")

    kept = [req_name(l.split(": ", 1)[1]) for l in out if l.startswith("Requires-Dist: ")]
    leftover = sorted(set(kept) & set(REMOVED_DISTRIBUTIONS))
    if leftover:
        failures.append(f"METADATA: removed distributions still required: {leftover}")
    if [l for l in out if l.startswith("Version: ")] != [f"Version: {dist_version}"]:
        failures.append(f"METADATA: Version is not {dist_version!r}")
    if not any(l.startswith("Metadata-Version: 2.4") for l in out):
        failures.append("METADATA: License-Expression needs Metadata-Version 2.4")
    if any("extra ==" in l for l in out) or any(l.startswith("Provides-Extra") for l in out):
        failures.append("METADATA: an extra survived")
    missing = sorted(set(REMOVED_DISTRIBUTIONS) - {req_name(d) for d in dropped})
    if missing:
        notes.append(f"removed.py lists distributions upstream no longer requires: {missing}")
    for name in DROP_UPPER_BOUND:
        if name not in capped:
            failures.append(f"METADATA: {name} not found to drop its upper bound")
    notes.append(f"METADATA: {len(kept)} requirements kept, {sum('extra ==' not in d for d in dropped)} removed, "
                 f"{sum('extra ==' in d for d in dropped)} extra-only dropped, {len(ADDED_REQUIREMENTS)} added")
    return "\n".join(out) + "\n\n" + readme, failures, notes
