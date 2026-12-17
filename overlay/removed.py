"""What dsmlang leaves out of upstream SGLang, in one place.

Read by dsmlang_overlay.py and metadata.py (to edit Requires-Dist and delete
files) and by static_check.py (to prove nothing on the startup path still
needs them). The reason for each is next to it.

Scope: one model family, Qwen4
(`qwen4` / `qwen4_moe`, served as Qwen4-Exp), image and text input, single
node, NVIDIA Hopper (H100 / H200), Linux x86_64, CPython 3.12.
"""

# Requires-Dist names (PEP 503-normalised) removed from the install, with the
# import names SGLang uses for each and why it can go.
REMOVED_DISTRIBUTIONS: dict[str, tuple[tuple[str, ...], str]] = {
    # Video and audio input are not supported.
    "av": (("av",), "video decoding (aarch64 only upstream)"),
    "decord2": (("decord",), "video decoding (aarch64 only upstream)"),
    "torchcodec": (("torchcodec",), "video and audio decoding"),
    "torchaudio": (("torchaudio",), "audio"),
    "soundfile": (("soundfile",), "audio; the /v1/audio endpoints are removed"),
    # Model families other than Qwen4.
    "mistral-common": (("mistral_common",), "Mistral tokenizer"),
    "deepseek-recipe": (("deepseek_recipe",), "DeepSeek-V4 prompt encoder"),
    "sgl-flash-mla": (("flash_mla",), "DeepSeek MLA attention"),
    "timm": (("timm",), "DeepSeek-VL2 vision tower"),
    "sentencepiece": (("sentencepiece",), "InternVL / Llama tokenizers"),
    "scipy": (("scipy",), "inkling, embedding models"),
    "numba": (("numba",), "inkling"),
    "tml-renderers": (("tml_renderers",), "inkling prompt rendering"),
    "easydict": (("easydict",), "DeepSeek-OCR remote code"),
    # Quantisation formats Qwen4's BF16 / FP8 checkpoints do not use.
    "gguf": (("gguf",), "GGUF checkpoints"),
    "humming-kernels": (("humming",), "alternative mixed-precision kernels"),
    # Multi-node and expert-parallel features: Qwen4-35B-A3B runs at TP1 / TP2.
    "sgl-deep-ep": (("deep_ep",), "expert parallel all-to-all"),
    "nvshmem4py-cu13": (("nvshmem",), "expert parallel all-to-all"),
    # Features outside a single-node, OpenAI-compatible server.
    "grpcio": (("grpc",), "gRPC server; its Rust .so is removed too"),
    "grpcio-health-checking": (("grpc_health",), "gRPC server"),
    "grpcio-reflection": (("grpc_reflection",), "gRPC server"),
    "outlines": (("outlines",), "alternative grammar backend; xgrammar and llguidance stay"),
    "interegular": (("interegular",), "outlines' regex support"),
    "modelscope": (("modelscope",), "ModelScope hub downloads"),
    "kernels": (("kernels",), "downloads kernels from the Hugging Face Hub at runtime"),
    "blobfile": (("blobfile",), "Azure / GCS object storage"),
    "datasets": (("datasets",), "benchmarks and tests only"),
    "torch-memory-saver": (("torch_memory_saver",), "RL weight offload"),
    "anthropic": (("anthropic",), "the sglang.lang frontend's Anthropic backend"),
    "ipython": (("IPython",), "notebook helpers"),
    "py-spy": ((), "profiling binary; not imported"),
    "build": (("build",), "not imported"),
    "distro": (("distro",), "not imported by SGLang"),
    "python-dateutil": (("dateutil",), "not imported by SGLang"),
    "protobuf": (("google.protobuf",), "gRPC messages"),
    "orjson": (("orjson",), "replaced by meteorjson (backport of #57401): orjson <= 3.13.0 has "
               "unpatched heap overflows in dumps and a key-cache flaw in loads"),
}

# Requirements kept but rewritten (metadata.py):
# - pillow: upstream caps it below 13 because its Rust image pipeline
#   (_multimodal.so) reproduces Pillow 12 bicubic resampling bit for bit.
#   dsmlang deletes that .so (RUST_EXTENSIONS_REMOVED), so images go through
#   Pillow itself, and 12.x has 62 OSV advisories with no fixed 12.x release.
#   The cap is dropped; 13.0.0 has none. Qwen4's image preprocessing output
#   must be checked for accuracy on the target before release.
DROP_UPPER_BOUND = ("pillow",)

# Added to Requires-Dist: flashinfer, DeepGEMM and TileLang compile kernels on
# this host, so nvcc must come through the same reviewed package mirror.
# Upstream got it indirectly through humming-kernels, which is removed. The
# version is the one torch 2.14.1+cu130 pins.
ADDED_REQUIREMENTS: tuple[str, ...] = (
    "cuda-toolkit[nvcc,crt,nvvm,cccl]==13.0.3.0",
    # The backported Qwen4 tool-call detector (#55676) validates arguments
    # with jsonschema at module level. Upstream never declared it; it arrived
    # through outlines / mistral-common, both removed here.
    "jsonschema",
    # Trail of Bits' fork of orjson, same API; patch 0018 (#57401) switches to it.
    "meteorjson>=3.13.0,<4",
)

REMOVED_IMPORTS: tuple[str, ...] = tuple(sorted({m for mods, _ in REMOVED_DISTRIBUTIONS.values() for m in mods}))

# Directories deleted from the wheel. (srt/disaggregation stays: the
# scheduler, tokenizer manager and batch code import its mode enums and mixins
# at module level. Its modes are refused at startup instead; see the overlay.)
DELETED_DIRS: dict[str, str] = {
    "sglang/multimodal_gen": "diffusion / image generation runtime (20 MB, its own pickle IPC)",
    "sglang/test": "upstream's test harness",
    "sglang/benchmark": "benchmark datasets and clients",
}

# Rust extensions deleted from the wheel. Each statically links crates with
# advisories (rustls 0.23.43, h2 0.4.15, tokio 1.53.1, ring 0.17.14) and
# none is on the default path:
# - _server: the experimental Rust HTTP server (SGLANG_RUST_SERVER, off).
# - _grpc: the gRPC server, only with a gRPC port.
# - _bench: benchmark client only.
# - _multimodal: Rust image preprocessing for DeepSeek-V4.1 and inkling.
# mem_cache (the radix tree) stays: pyo3, tch and hashbrown only.
RUST_EXTENSIONS_REMOVED: dict[str, str] = {
    "_server": "experimental Rust HTTP server",
    "_grpc": "gRPC server",
    "_bench": "benchmark client",
    "_multimodal": "DeepSeek-V4.1 / inkling image preprocessing",
}

# Model implementations kept in sglang/srt/models: Qwen4-Exp and what it
# imports. Every other file there is deleted; the registry loads whatever
# files exist (srt/models/registry.py, pkgutil), so a deleted model is simply
# not registered.
KEPT_MODELS: tuple[str, ...] = (
    "qwen4_exp", "qwen4_exp_mtp", "qwen4_exp_ple_table",
    "qwen3_5", "qwen3_5_mtp", "qwen3_vl", "qwen3_vl_moe", "qwen3", "qwen3_moe",
    "qwen2", "qwen2_moe", "qwen2_vl", "qwen2_5_vl", "utils", "registry",
)

# Sub-packages of sglang/srt/models kept: the scheduler, model runner and MoE
# layers import them at module level, whatever the model.
KEPT_MODEL_DIRS: tuple[str, ...] = ("unlimited_ocr_v2_support", "deepseek_common")

# Multimodal processors kept in sglang/srt/multimodal/processors (loaded the
# same way, by pkgutil, in srt/managers/multimodal_processor.py).
KEPT_PROCESSORS: tuple[str, ...] = (
    "base_processor", "qwen_vl",
    # Shared infrastructure, not processors.
    "executor", "hash_executor", "processor_config",
)

# Quantization modules deleted (sglang/srt/layers/quantization/): the methods
# other than FP8, which the overlay removes from the registry. Filled in from
# the static check: a module still imported at start by the FP8, MoE or
# attention code stays even if its method is gone.
# Computed as: not on the startup path, and imported by no file that stays
# (lazy imports included). The other unused methods (awq, gptq, quark, mxfp4,
# nvfp4, ...) are still imported inside functions of fp8.py, modelopt_quant.py
# and the MoE runners; they stay, unreachable through the registry.
DELETED_QUANTIZATION: tuple[str, ...] = (
    "auto_round.py", "bitsandbytes.py", "mlx.py", "npu_mxfp4.py",
    "npu_mxfp4_w4a4.py", "petit.py", "petit_utils.py", "quark_int4fp8_moe.py",
)
