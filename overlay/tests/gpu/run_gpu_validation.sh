#!/usr/bin/env bash
# GPU validation of a built dsmlang wheel on a rented Hopper machine.
#
#   bash run_gpu_validation.sh <bundle-dir> [options]
#
# <bundle-dir> holds what build.sh produced:
#   dsmlang-*.whl, dsmlang-*.whl.sha256 (optional), requirements-hashes.txt
#
# Options:
#   --runs LIST     comma-separated runs (default: every run this machine can do)
#                   fp8, fp8-mtp, bf16, bf16-mtp
#   --tp N          tensor parallel size for the bf16 runs (default: 1 if one
#                   GPU has >= 120 GB, else 2 if there are two GPUs)
#   --work DIR      where the venv, checkpoints and results go (default: /root/dsmlang-gpu)
#   --context N     --context-length for every run (default: 32768)
#   --port N        server port (default: 30000)
#
# What it does, failing closed at each step:
#   1. checks the machine (Hopper GPU, CUDA 13 driver, glibc, disk);
#   2. installs the wheel with its hash-pinned dependencies in a fresh venv;
#   3. downloads Qwen/Qwen4-35B-A3B(-FP8) at the reviewed revisions;
#   4. for each run starts `sglang serve`, runs gpu_checks.py against it, stops it,
#      and scans the server log (IPC allowlist, flashinfer downloads, tracebacks);
#   5. writes report.md and packs <work>/results-*.tar.gz to bring back.
#
# Needs no credential: both checkpoints are public. Do not put tokens on a
# rented machine; nothing here reads one.
set -euo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
BUNDLE="$(cd "${1:?usage: run_gpu_validation.sh <bundle-dir> [options]}" && pwd)"; shift
RUNS=""; TP=""; WORK=/root/dsmlang-gpu; CONTEXT=32768; PORT=30000
while [ $# -gt 0 ]; do
    case "$1" in
        --runs) RUNS="$2"; shift 2 ;;
        --tp) TP="$2"; shift 2 ;;
        --work) WORK="$2"; shift 2 ;;
        --context) CONTEXT="$2"; shift 2 ;;
        --port) PORT="$2"; shift 2 ;;
        *) echo "unknown option $1" >&2; exit 2 ;;
    esac
done

# Reviewed checkpoint revisions (the BF16 one is overlay/tests/qwen4-remote-code/REVISION).
BF16_REPO=Qwen/Qwen4-35B-A3B;     BF16_REV=c93e56b88723044caa5fb44d752795e41f7a0cc8
FP8_REPO=Qwen/Qwen4-35B-A3B-FP8;  FP8_REV=96ea0a8503cae69ab63ba4710bce595e50d2998e
UV_VERSION=0.9.17

STAMP="$(date -u +%Y%m%dT%H%M%SZ)"
OUT="$WORK/results-$STAMP"
mkdir -p "$OUT" "$WORK/models"
exec > >(tee -a "$OUT/driver.log") 2>&1
say() { echo "[gpu-validate $(date -u +%H:%M:%S)] $*"; }
die() { say "FAIL: $*"; echo "FAIL: $*" >> "$OUT/summary.txt"; finish 1; }
finish() {
    set +e  # always write the report and the tarball, whatever is missing
    {
        echo "# dsmlang GPU validation $STAMP"
        echo
        echo '```'; cat "$OUT/env.txt" 2>/dev/null; echo '```'
        echo
        echo '```'; cat "$OUT/summary.txt" 2>/dev/null; echo '```'
    } > "$OUT/report.md"
    tar -C "$WORK" -czf "$OUT.tar.gz" "$(basename "$OUT")"
    say "results: $OUT.tar.gz"
    exit "$1"
}

# ── 1. machine ────────────────────────────────────────────────────────────
say "checking the machine"
# Minimal Ubuntu/Debian images lack these; the driver needs curl (health checks)
# and, when uv is not installed, python3-venv to bootstrap it.
missing=""
command -v curl >/dev/null || missing="$missing curl"
command -v uv >/dev/null || python3 -c "import ensurepip" 2>/dev/null || missing="$missing python3-venv"
if [ -n "$missing" ]; then
    command -v apt-get >/dev/null || die "missing:$missing (no apt-get to install them)"
    say "installing$missing"
    DEBIAN_FRONTEND=noninteractive apt-get update -qq && \
        DEBIAN_FRONTEND=noninteractive apt-get install -y -qq $missing >/dev/null || die "apt-get install$missing failed"
fi
command -v nvidia-smi >/dev/null || die "nvidia-smi not found (no NVIDIA driver)"
GPUS="$(nvidia-smi --query-gpu=name,memory.total,compute_cap,driver_version --format=csv,noheader,nounits)"
NGPU="$(echo "$GPUS" | wc -l | tr -d ' ')"
GPU_MEM_MB="$(echo "$GPUS" | head -1 | cut -d, -f2 | tr -d ' ')"
CAP="$(echo "$GPUS" | head -1 | cut -d, -f3 | tr -d ' ')"
CUDA_DRV="$(nvidia-smi | sed -n 's/.*CUDA Version: *\([0-9.]*\).*/\1/p' | head -1)"
GLIBC="$(ldd --version 2>&1 | head -1 | grep -oE '[0-9]+\.[0-9]+$' || true)"
FREE_GB="$(df -Pk "$WORK" | awk 'NR==2 {print int($4/1024/1024)}')"
{
    echo "gpus:"; echo "$GPUS" | sed 's/^/  /'
    echo "driver CUDA: $CUDA_DRV"
    echo "glibc: $GLIBC"
    echo "kernel: $(uname -r)"
    echo "os: $(. /etc/os-release 2>/dev/null && echo "$PRETTY_NAME")"
    echo "cpus: $(nproc)  ram: $(awk '/MemTotal/ {print int($2/1024/1024) " GB"}' /proc/meminfo)"
    echo "free disk at $WORK: ${FREE_GB} GB"
    echo "wheel: $(cd "$BUNDLE" && ls dsmlang-*.whl)"
} > "$OUT/env.txt"
cat "$OUT/env.txt"
[ "$CAP" = "9.0" ] || die "GPU compute capability $CAP: dsmlang targets Hopper (9.0)"
case "$CUDA_DRV" in 13.*|1[4-9].*) ;; *) die "driver supports CUDA $CUDA_DRV; the wheel needs a CUDA 13 driver" ;; esac
python3 - "$GLIBC" <<'EOF' || die "glibc $GLIBC is older than 2.34 (wheel is manylinux_2_34)"
import sys; a, b = map(int, sys.argv[1].split(".")); sys.exit(0 if (a, b) >= (2, 34) else 1)
EOF

# Which runs this machine can do.
if [ -z "$TP" ]; then
    if [ "$GPU_MEM_MB" -ge 120000 ]; then TP=1; elif [ "$NGPU" -ge 2 ]; then TP=2; else TP=0; fi
fi
if [ -z "$RUNS" ]; then
    RUNS="fp8,fp8-mtp"
    [ "$TP" -gt 0 ] && RUNS="$RUNS,bf16,bf16-mtp"
fi
# Checkpoint sizes at the pinned revisions: FP8 60.2 GB, BF16 113.7 GB; the
# venv and uv cache take about 15 GB more.
NEED_GB=0
have_gb() {  # GB already downloaded into a checkpoint directory (a rerun keeps it)
    [ -d "$1" ] && du -sk "$1" | awk '{print int($1/1024/1024)}' || echo 0
}
case ",$RUNS," in *,fp8*) NEED_GB=$((NEED_GB + 62 - $(have_gb "$WORK/models/fp8"))) ;; esac
case ",$RUNS," in *,bf16*) NEED_GB=$((NEED_GB + 116 - $(have_gb "$WORK/models/bf16"))) ;; esac
[ "$NEED_GB" -ge 0 ] || NEED_GB=0
[ "$FREE_GB" -ge $((NEED_GB + 20)) ] || die "only ${FREE_GB} GB free; these runs need about $((NEED_GB + 20)) GB"
# The PLE n-gram embedding (about 20 GB in FP8, 41 GB in BF16) is kept in host
# memory by default (ple_offload_embedding), on top of the checkpoint reads.
RAM_GB="$(awk '/MemTotal/ {print int($2/1024/1024)}' /proc/meminfo)"
[ "$RAM_GB" -ge 96 ] || echo "WARN host RAM ${RAM_GB} GB: the offloaded PLE embedding may not fit; 128 GB or more is safer" >> "$OUT/summary.txt"
say "runs: $RUNS (bf16 tp=$TP)"
[ "$TP" -gt 0 ] || echo "SKIPPED bf16, bf16-mtp: one 80 GB GPU cannot hold the BF16 weights with room for the KV cache; rerun on an H200 or with 2 GPUs" >> "$OUT/summary.txt"

# ── 2. install ────────────────────────────────────────────────────────────
say "installing"
if ! command -v uv >/dev/null; then
    python3 -m venv "$WORK/uv-boot" || die "python3 -m venv failed (apt install python3-venv)"
    "$WORK/uv-boot/bin/pip" install -q "uv==$UV_VERSION"
    export PATH="$WORK/uv-boot/bin:$PATH"
fi
wheels=("$BUNDLE"/dsmlang-*.whl)
[ -f "${wheels[0]}" ] && [ ${#wheels[@]} = 1 ] || die "need exactly one dsmlang-*.whl in $BUNDLE"
[ -f "$BUNDLE/requirements-hashes.txt" ] || die "requirements-hashes.txt missing from $BUNDLE"
WHEEL="${wheels[0]}"
if [ -f "$WHEEL.sha256" ]; then
    (cd "$BUNDLE" && sha256sum -c "$(basename "$WHEEL").sha256") || die "wheel sha256 does not match"
fi
echo "wheel sha256: $(sha256sum "$WHEEL" | cut -d' ' -f1)" >> "$OUT/env.txt"
VENV="$WORK/venv"
rm -rf "$VENV"
uv venv -q -p 3.12 "$VENV"
# shellcheck disable=SC1091
. "$VENV/bin/activate"
uv pip sync -q --require-hashes "$BUNDLE/requirements-hashes.txt" || die "dependency install failed"
uv pip install -q --no-deps "$WHEEL" || die "wheel install failed"
uv pip check || die "uv pip check failed"
python -I - >> "$OUT/env.txt" <<'EOF'
import importlib.metadata as md, torch
print("torch", torch.__version__, "cuda", torch.version.cuda, "devices", torch.cuda.device_count())
for d in ("dsmlang", "flashinfer-python", "pillow", "transformers", "meteorjson"):
    print(d, md.version(d))
EOF
tail -6 "$OUT/env.txt"

# ── 3. checkpoints ────────────────────────────────────────────────────────
fetch() {  # repo rev dir
    say "downloading $1@$2"
    hf download "$1" --revision "$2" --local-dir "$3" >/dev/null || die "download of $1 failed"
}
case ",$RUNS," in *,fp8*) fetch "$FP8_REPO" "$FP8_REV" "$WORK/models/fp8" ;; esac
case ",$RUNS," in *,bf16*) fetch "$BF16_REPO" "$BF16_REV" "$WORK/models/bf16" ;; esac

# ── 4. runs ───────────────────────────────────────────────────────────────
SERVER_PID=""
stop_server() {
    [ -n "$SERVER_PID" ] || return 0
    kill -TERM -- "-$SERVER_PID" 2>/dev/null || true
    for _ in $(seq 60); do kill -0 "$SERVER_PID" 2>/dev/null || break; sleep 1; done
    kill -KILL -- "-$SERVER_PID" 2>/dev/null || true
    SERVER_PID=""
    for _ in $(seq 60); do
        [ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ] && break; sleep 1
    done
}
trap stop_server EXIT

FAILED=0
IFS=, read -r -a RUN_LIST <<< "$RUNS"
for run in "${RUN_LIST[@]}"; do
    dir="$OUT/$run"; mkdir -p "$dir"
    case "$run" in
        fp8|fp8-mtp) model="$WORK/models/fp8"; tp=1 ;;
        bf16|bf16-mtp) model="$WORK/models/bf16"; tp="$TP" ;;
        *) die "unknown run $run" ;;
    esac
    args=(serve --model-path "$model" --trust-remote-code --tp-size "$tp"
          --host 127.0.0.1 --port "$PORT" --context-length "$CONTEXT"
          --reasoning-parser qwen4 --tool-call-parser qwen4 --log-level info)
    case "$run" in
        *-mtp) args+=(--speculative-algorithm NEXTN --speculative-num-steps 3
                      --speculative-eagle-topk 1 --speculative-num-draft-tokens 4) ;;
    esac
    echo "sglang ${args[*]}" > "$dir/command.txt"
    say "[$run] starting: sglang ${args[*]}"
    setsid sglang "${args[@]}" > "$dir/server.log" 2>&1 &
    SERVER_PID=$!
    start=$(date +%s); ready=0
    # The first start JIT-compiles kernels (flashinfer builds from source), so allow an hour.
    while [ $(( $(date +%s) - start )) -lt 3600 ]; do
        kill -0 "$SERVER_PID" 2>/dev/null || break
        if curl -sf "http://127.0.0.1:$PORT/health_generate" >/dev/null 2>&1; then ready=1; break; fi
        sleep 10
    done
    startup=$(( $(date +%s) - start ))
    if [ "$ready" != 1 ]; then
        say "[$run] server did not become ready (${startup}s); last log lines:"
        tail -40 "$dir/server.log"
        echo "FAIL $run: server not ready after ${startup}s (see $run/server.log)" >> "$OUT/summary.txt"
        FAILED=1; stop_server; continue
    fi
    say "[$run] ready after ${startup}s"
    rc=0
    python -I "$HERE/gpu_checks.py" --base "http://127.0.0.1:$PORT" --run "$run" \
        --out "$dir/checks.json" || rc=$?
    stop_server
    # Log scan: things that must never appear.
    scan=""
    grep -q "is not allowed in an IPC message" "$dir/server.log" && scan="$scan ipc-allowlist"
    grep -q "FLASHINFER_NO_DOWNLOAD is set" "$dir/server.log" && scan="$scan flashinfer-cubin-missing"
    grep -qE "Fetching .* from https?://" "$dir/server.log" && scan="$scan flashinfer-download"
    grep -q "DsmlangPolicyError" "$dir/server.log" && scan="$scan policy-refused"
    tb="$(grep -c "^Traceback" "$dir/server.log" || true)"
    line="$run: startup ${startup}s, checks rc=$rc"
    [ -n "$scan" ] && line="$line, log:$scan"
    [ "$tb" != 0 ] && line="$line, tracebacks=$tb"
    if [ "$rc" = 0 ] && [ -z "$scan" ]; then echo "PASS $line" >> "$OUT/summary.txt"
    else echo "FAIL $line" >> "$OUT/summary.txt"; FAILED=1; fi
    python -I - "$dir/checks.json" >> "$OUT/summary.txt" <<'EOF' || true
import json, sys
for c in json.load(open(sys.argv[1]))["checks"]:
    print(f"    {'ok  ' if c['ok'] else 'FAIL'} {c['name']}: {c['detail'][:160]}")
EOF
done

say "done"
cat "$OUT/summary.txt"
finish "$FAILED"
