"""dsmlang: start-up policy. Installed as sglang/srt/dsmlang_policy.py.

Called by ServerArgs.resolve_once() before any checkpoint file is read, so it
runs for `sglang serve`, `python -m sglang.launch_server` and `Engine(...)`.
Each check refuses to start with a message saying why, rather than letting a
setting look as if it did something.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

# ── trust_remote_code: one reviewed checkpoint, nothing else ──────────────
# transformers' trust_remote_code is global: with it on, any Python file a
# checkpoint names runs. dsmlang allows it only for a local Qwen4 checkpoint
# directory whose Python files are exactly the ones reviewed, at
# Qwen/Qwen4-35B-A3B revision c93e56b88723044caa5fb44d752795e41f7a0cc8 (the
# -FP8 repository ships the same four files). To move to another revision,
# review its Python files and update this table in the overlay.
REMOTE_CODE_MODEL_TYPES = frozenset({"qwen4", "qwen4_moe"})
REMOTE_CODE_SHA256 = {
    "encoding_qwen4.py": "65b904c1196040fce39387469b9c94a80d005a031eef441fdcdc282f2ee50ad7",
    "processing_qwen4.py": "8dc71255f89c3011b1b5ff58fc273b924c758a7cc08b80655a319d41b582bef8",
    "qwen4_detector.py": "c2d6667ed07497bda43030ad7e5b971d5248dd36a1e95f85fa2d80c8f42c3e05",
    "tokenization_qwen4.py": "ce4252e2cbc736892abbb28b20270c3aa72246c42699367d926de1128e6eaa18",
}

# Environment variables that would switch a removed feature back on.
_REFUSED_ENV = {
    "SGLANG_USE_PICKLE_IPC": "pickle-based IPC is removed; messages are msgpack",
    "SGLANG_RUST_SERVER": "the Rust HTTP server is not shipped",
    "SGLANG_USE_MODELSCOPE": "ModelScope downloads are not supported",
    "SGLANG_EXTERNAL_MODEL_PACKAGE": "only the bundled Qwen4 implementation is served",
}


class DsmlangPolicyError(ValueError):
    pass


def _truthy(value: str) -> bool:
    return value.strip().lower() not in ("", "0", "false", "no", "off")


def check_environment() -> None:
    for var, why in _REFUSED_ENV.items():
        value = os.environ.get(var)
        if value is not None and _truthy(value):
            raise DsmlangPolicyError(f"{var} is not supported by dsmlang ({why}); unset it.")
    # flashinfer compiles its kernels from the sources in flashinfer-python;
    # NVIDIA's prebuilt cubins would be downloaded at run time from outside the
    # package mirror.
    os.environ["FLASHINFER_NO_DOWNLOAD"] = "1"


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check_remote_code_dir(path: str, what: str) -> None:
    root = Path(path)
    if not root.is_dir():
        raise DsmlangPolicyError(
            f"--trust-remote-code needs {what} to be a local checkpoint directory "
            f"(got {path!r}); download the reviewed revision to the mirror first.")
    config = root / "config.json"
    model_type = None
    if config.is_file():
        model_type = json.loads(config.read_text(encoding="utf-8")).get("model_type")
    if model_type not in REMOTE_CODE_MODEL_TYPES:
        raise DsmlangPolicyError(
            f"--trust-remote-code is allowed only for Qwen4 checkpoints "
            f"({sorted(REMOTE_CODE_MODEL_TYPES)}); {what} has model_type {model_type!r}.")
    found = {p.relative_to(root).as_posix(): p for p in root.rglob("*.py")}
    unexpected = sorted(set(found) - set(REMOTE_CODE_SHA256))
    if unexpected:
        raise DsmlangPolicyError(
            f"{what} contains Python files that were not reviewed: {unexpected}")
    for name, digest in REMOTE_CODE_SHA256.items():
        p = found.get(name)
        if p is None:
            raise DsmlangPolicyError(f"{what} is missing the reviewed file {name}")
        got = _sha256(p)
        if got != digest:
            raise DsmlangPolicyError(
                f"{what}/{name} does not match the reviewed version "
                f"(sha256 {got}, expected {digest})")


# dsmlang serves Qwen4 in BF16 and FP8 only.
ALLOWED_QUANTIZATION = frozenset({None, "fp8"})
ALLOWED_KV_CACHE_DTYPES = frozenset({"auto", "bf16", "bfloat16", "fp8_e4m3"})


# Files from which ModelConfig reads a quantization method besides config.json.
_OTHER_QUANT_FILES = ("hf_quant_config.json", "quant_model_description.json")


def check_checkpoint_quantization(path, what: str) -> None:
    """A local checkpoint must be BF16 (no quantization config) or FP8.

    ModelConfig would refuse any other quant_method too (the registry holds fp8
    alone), but only once a GPU worker builds it; this refuses at start.
    """
    root = Path(path)
    if not root.is_dir():
        return  # a hub id: ModelConfig refuses other methods after download
    for name in _OTHER_QUANT_FILES:
        if (root / name).exists():
            raise DsmlangPolicyError(
                f"{what} contains {name}: only BF16 and FP8 checkpoints are supported.")
    config = root / "config.json"
    if not config.is_file():
        return
    data = json.loads(config.read_text(encoding="utf-8"))
    for section in (data, data.get("text_config") or {}):
        for key in ("quantization_config", "compression_config"):
            qc = section.get(key)
            if qc is None:
                continue
            method = qc.get("quant_method") if isinstance(qc, dict) else None
            if method != "fp8":
                raise DsmlangPolicyError(
                    f"{what} is quantized with {method!r} ({key}): only BF16 and "
                    f"FP8 (quant_method 'fp8') checkpoints are supported.")


def check_server_args(args) -> None:
    """Refuse settings dsmlang does not support. `args` is a ServerArgs."""
    check_environment()

    def get(name, default=None):
        return getattr(args, name, default)

    mode = get("disaggregation_mode", "null")
    if mode not in (None, "null"):
        raise DsmlangPolicyError(
            f"--disaggregation-mode {mode} is not supported by dsmlang (single node only).")
    if get("enable_custom_logit_processor"):
        raise DsmlangPolicyError(
            "--enable-custom-logit-processor is not supported by dsmlang: custom "
            "logit processors arrive as serialized Python code (dill).")
    if get("grpc_port") or get("grpc_mode"):
        raise DsmlangPolicyError("gRPC serving is not supported by dsmlang.")
    if (get("tokenizer_worker_num") or 1) > 1:
        # Several tokenizer workers hand requests over in shared memory with
        # plain pickle (managers/multi_tokenizer_mixin.py).
        raise DsmlangPolicyError("--tokenizer-worker-num > 1 is not supported by dsmlang.")
    if get("enable_mis"):
        # Multi-item scoring trusts client delimiter positions (CVE-2026-149140).
        raise DsmlangPolicyError("--enable-mis (multi-item scoring) is not supported by dsmlang.")
    if get("enable_lora") or get("lora_paths"):
        # LoRA adapters are outside the Qwen4 BF16/FP8 scope; a client lora_path
        # could reach an assertion in the scheduler (CVE-2026-10300).
        raise DsmlangPolicyError("LoRA (--enable-lora / --lora-paths) is not supported by dsmlang.")
    if get("enable_trace"):
        # The trace exporter needs OpenTelemetry (not installed) and receives
        # spans with recv_pyobj (observability/trace_async.py).
        raise DsmlangPolicyError("--enable-trace is not supported by dsmlang.")
    # Weights: Qwen4 BF16 (no quantization) or Qwen4 FP8 (quant_method "fp8").
    # The quantization registry holds fp8 alone, so a checkpoint declaring any
    # other quant_method is refused by ModelConfig; these catch the flags.
    for flag, name in (("--quantization", "quantization"),
                       ("--speculative-draft-model-quantization",
                        "speculative_draft_model_quantization")):
        value = get(name)
        if value not in ALLOWED_QUANTIZATION:
            raise DsmlangPolicyError(
                f"{flag} {value} is not supported by dsmlang: only BF16 and FP8 "
                f"(fp8) checkpoints are.")
    for flag, name in (("--model-path", "model_path"),
                       ("--speculative-draft-model-path", "speculative_draft_model_path")):
        if get(name):
            check_checkpoint_quantization(get(name), flag)
    kv = get("kv_cache_dtype", "auto")
    if kv not in ALLOWED_KV_CACHE_DTYPES:
        raise DsmlangPolicyError(
            f"--kv-cache-dtype {kv} is not supported by dsmlang; use one of "
            f"{sorted(ALLOWED_KV_CACHE_DTYPES)}.")
    if get("trust_remote_code"):
        model_path = get("model_path")
        check_remote_code_dir(model_path, "--model-path")
        tokenizer_path = get("tokenizer_path")
        if tokenizer_path and os.path.abspath(tokenizer_path) != os.path.abspath(model_path):
            check_remote_code_dir(tokenizer_path, "--tokenizer-path")
