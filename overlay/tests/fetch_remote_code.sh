#!/usr/bin/env bash
# Download the reviewed Qwen4 remote code (and the checkpoint's config.json)
# from Hugging Face at the pinned revision, and check every file's SHA-256.
#
#   overlay/tests/fetch_remote_code.sh <out-dir>
#
# Writes <out-dir>/remote-code/*.py and <out-dir>/hf-Qwen4-35B-A3B-config.json,
# the layout smoke_linux.py --remote-code <out-dir>/remote-code expects. The
# hashes are the ones dsmlang_policy.REMOTE_CODE_SHA256 accepts; the files
# themselves are Qwen's (Apache-2.0) and are not kept in this repository.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
PIN="$HERE/qwen4-remote-code"
OUT="$(mkdir -p "$1/remote-code" && cd "$1" && pwd)"
REV="$(cat "$PIN/REVISION")"
BASE="https://huggingface.co/Qwen/Qwen4-35B-A3B/resolve/$REV"
while read -r sum name; do
    case "$name" in
        config.json) dest="$OUT/hf-Qwen4-35B-A3B-config.json" ;;
        *) dest="$OUT/remote-code/$name" ;;
    esac
    curl -sSfL --retry 3 "$BASE/$name" -o "$dest"
    got="$(python3 -c 'import hashlib,sys; print(hashlib.sha256(open(sys.argv[1],"rb").read()).hexdigest())' "$dest")"
    if [ "$got" != "$sum" ]; then
        echo "[remote-code] FAIL $name: sha256 $got, expected $sum" >&2
        rm -f "$dest"; exit 1
    fi
    echo "[remote-code] ok   $name"
done < "$PIN/SHA256SUMS"
