# dsmlang

An unofficial, hardened and reduced redistribution of
[SGLang](https://github.com/sgl-project/sglang) for serving Qwen4
vision-language models on NVIDIA Hopper GPUs. Not affiliated with, endorsed
by, or sponsored by the SGLang project or by Qwen.

`dsmlang X.Y.Z` is upstream's `sglang X.Y.Z` wheel with the changes below;
`dsmlang X.Y.Z.N` is a dsmlang fix on the same upstream release (pin
`dsmlang~=X.Y.Z.0` to take only those). The changes:

- Qwen4 support backported from SGLang's main branch (`qwen4` / `qwen4_moe`
  checkpoints such as `Qwen/Qwen4-35B-A3B` and `-FP8`, served as Qwen4-Exp;
  the Qwen4 reasoning and tool-call parsers; Qwen4 fixes for QSA sparse
  attention, GDN linear attention, PLE prefetch and MTP);
- pickle removed from inter-process messages: they are always msgpack, and
  the few pickled fields inside them go through a restricted unpickler;
- no serialized custom logit processors (dill), no gRPC server, no Rust HTTP
  server, no prefill/decode disaggregation, no audio endpoints, no LoRA, no
  multi-item scoring, no client `input_embeds`; client `input_ids` are checked
  against the vocabulary;
- `--trust-remote-code` allowed only for a local Qwen4 checkpoint whose
  Python files match the reviewed versions byte for byte;
- model implementations and multimodal processors reduced to Qwen4 and the
  Qwen modules it builds on;
- weights in BF16 or FP8 only (`Qwen/Qwen4-35B-A3B`, `Qwen/Qwen4-35B-A3B-FP8`):
  every other quantization method (AWQ, GPTQ, NVFP4, MXFP4, INT8,
  compressed-tensors, ...) is refused at startup, and the KV cache is
  BF16 or FP8 (`fp8_e4m3`);
- a smaller dependency set (no video/audio decoders, DeepSeek/Mistral/InternVL
  support, GGUF, expert-parallel communication, ModelScope, outlines), no
  extras, and Pillow 13 instead of upstream's Pillow 12 cap;
- JSON through `meteorjson` (Trail of Bits' fork of orjson) instead of orjson,
  as upstream SGLang does since #57401;
- flashinfer kernels compiled locally, never downloaded at run time;
- client media inline only by default: image and video URLs (`http(s)://`)
  are fetched only from hosts named with `--allowed-media-domains`, and local
  paths / `file://` only with `--allow-local-media-files`; send media as
  `data:` URLs or base64.

It provides the same `sglang` command and Python package. Uninstall `sglang`
first; the two cannot be installed side by side.

Target: Linux x86_64, CPython 3.12, NVIDIA H100 / H200, CUDA 13.0, single
node, image and text input. The host needs a C++ compiler and Python headers
for the kernels compiled at run time; `nvcc` comes from the `cuda-toolkit`
dependency.

Every modification is listed in the NOTICE file inside the wheel and marked
`dsmlang:` in the source. A CycloneDX SBOM is inside the wheel at
`.dist-info/sboms/dsmlang.cdx.json`.
