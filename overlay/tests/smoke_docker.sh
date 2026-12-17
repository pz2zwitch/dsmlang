#!/usr/bin/env bash
# Install a built dsmlang wheel with its hash-pinned dependencies in a clean
# Linux x86_64 container (no GPU) and run smoke_linux.py.
#
#   overlay/tests/smoke_docker.sh <work-dir from build.sh> <out-dir/remote-code of fetch_remote_code.sh>
#
# The venv lives in a named volume (dsmlang-smoke-venv) so a rerun does not
# download the CUDA wheels again; `docker volume rm dsmlang-smoke-venv` resets it.
set -euo pipefail
WORK="$(cd "$1" && pwd)"
RC="$(cd "$2" && pwd)"
HERE="$(cd "$(dirname "$0")" && pwd)"
docker run --rm --platform linux/amd64 \
    -v "$WORK":/work:ro -v "$RC":/rc:ro -v "$(dirname "$RC")":/rcparent:ro -v "$HERE":/tests:ro \
    -v dsmlang-smoke-venv:/venv -v dsmlang-smoke-uvcache:/root/.cache/uv \
    python:3.12-slim-bookworm bash -euo pipefail -c '
        pip install -q --root-user-action=ignore uv
        [ -x /venv/bin/python ] || uv venv -q /venv -p /usr/local/bin/python3.12
        . /venv/bin/activate
        uv pip sync -q --require-hashes /work/requirements-hashes.txt
        uv pip install -q --no-deps --reinstall /work/dist/dsmlang-*.whl
        uv pip check
        cd /tmp && python -s /tests/smoke_linux.py --remote-code /rcparent/remote-code --third-party /work/third-party-imports.json
    '
