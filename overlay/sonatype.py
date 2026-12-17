# Adapted from horo-next (overlay/sonatype.py). Copyright (c) 2026 horo-next contributors.
# MIT License: see LICENSES/MIT-horo-next.txt.
"""Sonatype's vulnerability data, through Sonatype Guide's OSS Index-compatible API.

Taken from horo-next. Used by sonatype_check.py (the build gate): OSV and
Sonatype overlap but are not the same, and an enterprise mirror running
Sonatype Repository Firewall judges by Sonatype's.

Needs SONATYPE_GUIDE_TOKEN (a Guide personal access token). Without one,
`available()` is False and the gate refuses to pass.
"""
from __future__ import annotations

import base64
import json
import os
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request

ENDPOINT = os.environ.get("SONATYPE_GUIDE_URL", "https://api.guide.sonatype.com/api/v3/component-report")
BATCH = 128  # OSS Index's per-request limit


def token() -> str:
    return os.environ.get("SONATYPE_GUIDE_TOKEN", "").strip()


def available() -> bool:
    return bool(token())


def _post(purls: list[str]) -> list[dict]:
    auth = base64.b64encode(f"dsmlang:{token()}".encode()).decode()  # user name is ignored for a PAT
    req = urllib.request.Request(ENDPOINT, data=json.dumps({"coordinates": purls}).encode(), method="POST",
                                 headers={"Content-Type": "application/json", "Authorization": f"Basic {auth}"})
    for attempt in range(4):
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                return json.load(r)
        except urllib.error.HTTPError as e:
            if e.code == 401:
                sys.exit("[sonatype] 401 Unauthorized: SONATYPE_GUIDE_TOKEN was rejected")
            if e.code == 429 and attempt < 3:
                time.sleep(10 * (attempt + 1))
                continue
            sys.exit(f"[sonatype] HTTP {e.code} from {ENDPOINT}: {e.read()[:300]!r}")
    sys.exit("[sonatype] rate limited; gave up after retries")


def _key(purl: str) -> str:
    """Compare purls as Sonatype may echo them: `%40` or `@`, any case, and
    PyPI names with `_`/`.` for `-`."""
    p = urllib.parse.unquote(purl).lower()
    if p.startswith("pkg:pypi/"):
        name, _, ver = p[len("pkg:pypi/"):].partition("@")
        p = "pkg:pypi/" + re.sub(r"[-_.]+", "-", name) + "@" + ver
    return p


NOT_RETURNED = {"id": "NOT-RETURNED", "title": "Sonatype returned no result for this component",
                "cvssScore": None}


def report(purls: list[str]) -> dict[str, list[dict]]:
    """{purl: [vulnerability, ...]} for every purl asked about; an empty list is
    clean. A purl Sonatype did not answer for is NOT treated as clean: it
    carries NOT_RETURNED, so callers fail closed."""
    purls = sorted(set(purls))
    asked = {_key(p): p for p in purls}
    out: dict[str, list[dict]] = {}
    for i in range(0, len(purls), BATCH):
        for r in _post(purls[i:i + BATCH]):
            p = asked.get(_key(r.get("coordinates", "")))
            if p:
                out[p] = r.get("vulnerabilities", [])
    for p in purls:
        out.setdefault(p, [NOT_RETURNED])
    return out


def pypi_purl(name: str, version: str) -> str:
    return f"pkg:pypi/{name}@{version}"


def first_clean(purl_of, candidates: list[str]) -> str | None:
    """The first candidate version (in the order given) Sonatype reports clean."""
    if not candidates:
        return None
    res = report([purl_of(v) for v in candidates])
    return next((v for v in candidates if not res.get(purl_of(v))), None)
