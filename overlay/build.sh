#!/usr/bin/env bash
# Build dsmlang from one upstream SGLang release, end to end.
#
#   overlay/build.sh <dsmlang-version> <work-dir> [--allow-cooldown]
#
# <dsmlang-version> is X.Y.Z, built from upstream sglang X.Y.Z, or X.Y.Z.N
# (N >= 1), a dsmlang fix built from the same upstream release.
#
# fetch → Qwen4 backport → overlay → static check → resolve → OSV audit
# (Python and Rust) → SBOM → Sonatype check → repack → SBOM release copy and
# schema check. Every step fails closed; nothing is published from here.
# --allow-cooldown is for testing a release younger than the 14-day cooldown
# and is recorded in fetch.json and the SBOM.
#
# DSMLANG_AUDIT_FAIL=1 is release mode: any advisory (OSV or Sonatype) stops
# the build, and so does a missing SONATYPE_GUIDE_TOKEN.
set -euo pipefail

DIST_VERSION="$1"
WORK="$(mkdir -p "$2" && cd "$2" && pwd)"
shift 2
HERE="$(cd "$(dirname "$0")" && pwd)"
PY="${PYTHON:-python3} -s -E"
# Upstream's version: the first three segments, checked.
VERSION="$(cd "$HERE" && $PY -c "import sys, metadata; print(metadata.upstream_version(sys.argv[1]))" "$DIST_VERSION")"
echo "[build] dsmlang $DIST_VERSION from sglang $VERSION"
FAIL="${DSMLANG_AUDIT_FAIL:+--fail}"

$PY "$HERE/fetch_upstream.py" "$VERSION" "$WORK" "$@"
$PY "$HERE/apply_patches.py" "$WORK/tree" "$VERSION"
$PY "$HERE/dsmlang_overlay.py" "$WORK/tree" "$VERSION" "$DIST_VERSION"
$PY "$HERE/static_check.py" "$WORK/tree" --report "$WORK/static-check.txt" \
    --third-party "$WORK/third-party-imports.json"
$PY "$HERE/resolve_requirements.py" "$WORK/tree" "$WORK"

# OSV: every dependency, plus upstream sglang at this version — the advisories
# filed against sglang are the ones a reviewer will ask about — and the Rust
# crates linked into the one extension kept from upstream's wheel.
rm -f "$WORK/audit-$VERSION.json" "$WORK/release-notes.md"
{ cat "$WORK/requirements.txt"; echo "sglang==$VERSION"; } > "$WORK/audit-input.txt"
uvx --with packaging python -s -E "$HERE/audit.py" "$WORK/audit-input.txt" dsmlang-core \
    --notes "$WORK/release-notes.md" --json "$WORK/audit-$VERSION.json" $FAIL
$PY -c "import sys; sys.path.insert(0, '$HERE'); import sbom; print('\n'.join(f'{n}=={v}' for n, v in sbom.RUST_CRATES.items()))" \
    > "$WORK/audit-crates.txt"
uvx --with packaging python -s -E "$HERE/audit.py" "$WORK/audit-crates.txt" dsmlang-rust-extension \
    --ecosystem crates.io --notes "$WORK/release-notes.md" --json "$WORK/audit-$VERSION.json" $FAIL

# The SBOM goes into the tree so the wheel carries it (PEP 770).
$PY "$HERE/sbom.py" generate "$WORK/tree" "$WORK/fetch.json" "$WORK/requirements.txt" \
    --dist-version "$DIST_VERSION"
SBOM="$(ls "$WORK"/tree/*.dist-info/sboms/dsmlang.cdx.json)"

if [ -n "${SONATYPE_GUIDE_TOKEN:-}" ]; then
    uvx --with packaging python -s -E "$HERE/sonatype_check.py" "$SBOM" \
        --notes "$WORK/release-notes.md" --json "$WORK/audit-$VERSION.json" $FAIL
elif [ -n "$FAIL" ]; then
    echo "[sonatype] SONATYPE_GUIDE_TOKEN is not set — release mode needs the Sonatype check" >&2
    exit 1
else
    echo "[sonatype] WARN SONATYPE_GUIDE_TOKEN is not set — Sonatype check skipped (not for release)"
    printf '\nSonatype: NOT CHECKED (no SONATYPE_GUIDE_TOKEN)\n' >> "$WORK/release-notes.md"
fi

$PY "$HERE/repack_wheel.py" "$WORK/tree" "$WORK/fetch.json" "$WORK/dist" "$DIST_VERSION"
WHEEL="$(ls "$WORK"/dist/dsmlang-"$DIST_VERSION"-*.whl)"
SBOM="$(ls "$WORK"/tree/*.dist-info/sboms/dsmlang.cdx.json)"  # repack renamed the dist-info
$PY "$HERE/sbom.py" release-copy "$WHEEL" "$SBOM" --out "$WORK/dist/dsmlang-$DIST_VERSION.cdx.json"

# Review systems reject an SBOM that does not validate; check both copies.
uvx --with 'cyclonedx-python-lib[json-validation]==11.12.0' python -s -E -c "
import sys
from cyclonedx.schema import SchemaVersion
from cyclonedx.validation.json import JsonStrictValidator
v = JsonStrictValidator(SchemaVersion.V1_5)
for f in sys.argv[1:]:
    err = v.validate_str(open(f).read())
    sys.exit(f'[sbom] {f}: invalid CycloneDX 1.5: {err}') if err else print('[sbom] ok   valid CycloneDX 1.5:', f.rsplit('/', 1)[-1])
" "$SBOM" "$WORK/dist/dsmlang-$DIST_VERSION.cdx.json"
