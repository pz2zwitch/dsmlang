"""Turn an unpacked upstream SGLang wheel into the dsmlang package tree.

    python overlay/dsmlang_overlay.py <tree> <expected-version> [<dsmlang-version>]

<tree> is what fetch_upstream.py unpacked (`sglang/` plus
`sglang-X.Y.Z.dist-info/`) with apply_patches.py's Qwen4 backport applied.
Only Python files and metadata change; the one compiled extension kept
(the radix-tree mem_cache) is upstream's, byte for byte.

Two kinds of step:

* Code edits use EXACT anchors and fail if the anchor moved or appears a
  different number of times. A hardening edit silently skipped would ship a
  wheel that builds, installs and is not hardened.
* Metadata edits are checked by POSTCONDITION (metadata.py).

static_check.py then re-reads the result independently. Every edit is marked
`dsmlang:` in the source (Apache-2.0 §4(b)) and summarised in NOTICE.
"""
from __future__ import annotations

import re
import shutil
import sys
from pathlib import Path

import metadata
from removed import (DELETED_DIRS, DELETED_QUANTIZATION, KEPT_MODEL_DIRS, KEPT_MODELS, KEPT_PROCESSORS,
                     RUST_EXTENSIONS_REMOVED)

HERE = Path(__file__).resolve().parent
ROOT = Path(sys.argv[1]).resolve()
EXPECTED_VERSION = sys.argv[2]
DIST_VERSION = sys.argv[3] if len(sys.argv) > 3 else EXPECTED_VERSION
SG = ROOT / "sglang"

failures: list[str] = []


def fail(msg: str) -> None:
    failures.append(msg)
    print(f"[overlay] FAIL {msg}")


def ok(msg: str) -> None:
    print(f"[overlay] ok   {msg}")


def edit(path: str, old: str, new: str, count: int = 1) -> None:
    p = ROOT / path
    if not p.exists():
        return fail(f"{path}: file missing")
    text = p.read_text(encoding="utf-8")
    found = text.count(old)
    if found != count:
        return fail(f"{path}: expected {count} anchor(s), found {found}: {old.strip().splitlines()[0][:70]!r}")
    p.write_text(text.replace(old, new), encoding="utf-8")
    ok(path)


def remove_path(rel: str, must_exist: bool = True) -> None:
    p = ROOT / rel
    if p.is_dir():
        shutil.rmtree(p)
        ok(f"deleted {rel}/")
    elif p.exists():
        p.unlink()
        ok(f"deleted {rel}")
    elif must_exist:
        fail(f"{rel}: expected to delete it, missing")


def install(src: str, dst: str) -> None:
    shutil.copyfile(HERE / src, ROOT / dst)
    ok(f"{dst} (added)")


dist_infos = list(ROOT.glob("sglang-*.dist-info"))
if len(dist_infos) != 1:
    sys.exit(f"[overlay] FAIL expected one sglang-*.dist-info in {ROOT}, found {len(dist_infos)}")
DIST_INFO = dist_infos[0]
if not (SG / "srt/configs/qwen4_exp.py").read_text(encoding="utf-8").count("def normalize_qwen4_config_dict"):
    sys.exit("[overlay] FAIL the Qwen4 backport is not applied (run apply_patches.py first)")

# ── 1. Start-up policy ───────────────────────────────────────────────────
# One module holds every refusal (removed features switched back on by an
# environment variable or flag, trust_remote_code outside the reviewed Qwen4
# files). ServerArgs.resolve_once() runs it before reading any checkpoint.
install("runtime/policy.py", "sglang/srt/dsmlang_policy.py")
edit("sglang/srt/server_args.py",
     "        from sglang.srt.arg_groups.pipeline import run_resolution_pipeline\n"
     "\n"
     "        self._input_frozen = True\n",
     "        from sglang.srt.arg_groups.pipeline import run_resolution_pipeline\n"
     "        from sglang.srt.dsmlang_policy import check_server_args\n"
     "\n"
     "        # dsmlang: refuse unsupported settings before any checkpoint file is read.\n"
     "        check_server_args(self)\n"
     "\n"
     "        self._input_frozen = True\n")

# ── 2. Pickle IPC: removed, not switched off ─────────────────────────────
# Upstream's default sends every tokenizer/scheduler/detokenizer message with
# ZMQ send_pyobj / recv_pyobj. dsmlang removes that branch: messages are
# msgpack (upstream's other, opt-in path). Fields msgpack cannot carry are
# still pickled inside a message; they are decoded by a restricted unpickler
# (runtime/ipc_unpickler.py) instead of pickle.loads.
install("runtime/ipc_unpickler.py", "sglang/srt/utils/dsmlang_ipc_unpickler.py")
edit("sglang/srt/environ.py",
     "    SGLANG_USE_PICKLE_IPC = EnvBool(True)\n",
     "    # dsmlang: pickle IPC is removed; dsmlang_policy refuses to start if this is set.\n"
     "    SGLANG_USE_PICKLE_IPC = EnvBool(False)\n")
IO = "sglang/srt/managers/io_struct.py"
edit(IO, "_USE_PICKLE_IPC = envs.SGLANG_USE_PICKLE_IPC.get()\n",
     "# dsmlang: messages are always msgpack; the pickle IPC branch is removed.\n"
     "_USE_PICKLE_IPC = False\n")
edit(IO, "from sglang.srt.environ import envs\n",
     "from sglang.srt.environ import envs\n"
     "from sglang.srt.utils.dsmlang_ipc_unpickler import ipc_loads\n")
edit(IO,
     "        # Already materialized: the embedded Rust server attaches in-process\n"
     "        # objects (native-MM `mm_inputs`) without a pickle hop.\n"
     "        return obj\n"
     "    return pickle.loads(obj.data)\n",
     "        # Already materialized: the embedded Rust server attaches in-process\n"
     "        # objects (native-MM `mm_inputs`) without a pickle hop.\n"
     "        return obj\n"
     "    # dsmlang: restricted unpickler, not pickle.loads.\n"
     "    return ipc_loads(obj.data)\n")
edit(IO,
     "    if isinstance(obj, PickleWrapper):\n"
     "        obj = pickle.loads(obj.data)\n",
     "    if isinstance(obj, PickleWrapper):\n"
     "        # dsmlang: restricted unpickler, not pickle.loads.\n"
     "        obj = ipc_loads(obj.data)\n")
for fn, call in (("sock_send", "        socket.send_pyobj(obj, flags=flags, protocol=pickle.HIGHEST_PROTOCOL)\n        return\n"),
                 ("sock_recv", "        return socket.recv_pyobj(flags=flags)\n"),
                 ("async_sock_send", "        await socket.send_pyobj(obj, flags=flags, protocol=pickle.HIGHEST_PROTOCOL)\n        return\n"),
                 ("async_sock_recv", "        return await socket.recv_pyobj(flags=flags)\n")):
    edit(IO, "    if _USE_PICKLE_IPC:\n" + call + "\n",
         f"    # dsmlang: no send_pyobj / recv_pyobj branch ({fn}).\n")
edit("sglang/srt/utils/msgpack_utils.py",
     "    unpickler = pickle.Unpickler(io.BytesIO(b\"\".join(pickled)))\n",
     "    # dsmlang: restricted unpickler, not pickle.Unpickler.\n"
     "    from sglang.srt.utils.dsmlang_ipc_unpickler import IpcUnpickler\n"
     "\n"
     "    unpickler = IpcUnpickler(io.BytesIO(b\"\".join(pickled)))\n")

# ── 3. Custom logit processors: serialized code, removed ─────────────────
# A request may carry a logit processor as dill-pickled Python, run by the
# scheduler (with --enable-custom-logit-processor). dsmlang removes the
# deserializer; dill is not installed at all (upstream never declared it, it
# arrived through `datasets`). The flag is refused by dsmlang_policy.
CLP = "sglang/srt/sampling/custom_logit_processor.py"
edit(CLP, "import dill\n", "")
edit(CLP,
     "    data = meteorjson.loads(json_str)\n"
     "    return dill.loads(bytes.fromhex(data[\"callable\"]))\n",
     "    # dsmlang: serialized (dill) logit processors are never deserialized.\n"
     "    raise ValueError(\"custom logit processors are not supported by dsmlang\")\n")
edit(CLP,
     "        return json.dumps({\"callable\": dill.dumps(cls).hex()})\n",
     "        # dsmlang: no dill; serialized logit processors are not supported.\n"
     "        raise NotImplementedError(\"custom logit processors are not supported by dsmlang\")\n")

# ── 4. Rust extensions: four removed, none compiled at run time ──────────
# See removed.RUST_EXTENSIONS_REMOVED. The loader would otherwise also build
# a missing extension with cargo into a user cache, or load one from that
# cache: dsmlang loads only what the wheel ships.
for name in RUST_EXTENSIONS_REMOVED:
    hits = list((SG / "srt/rust_extensions").glob(f"{name}.*.so"))
    if len(hits) != 1:
        fail(f"rust_extensions/{name}: expected one .so, found {len(hits)}")
    for h in hits:
        h.unlink()
        ok(f"deleted {h.relative_to(ROOT)}")
edit("sglang/srt/rust_extensions/loader.py",
     "    if workspace is None:\n"
     "        workspace = _RUST_WORKSPACE\n",
     "    # dsmlang: only extensions bundled in the wheel are loaded; nothing is\n"
     "    # compiled with cargo or taken from a cache at run time.\n"
     "    if load_module.rsplit(\".\", 1)[-1] in _DSMLANG_REMOVED_EXTENSIONS:\n"
     "        raise ModuleNotFoundError(\n"
     "            f\"{load_module} is not shipped by dsmlang\", name=load_module\n"
     "        )\n"
     "    module = _import_bundled_extension(load_module)\n"
     "    if module is None:\n"
     "        raise ModuleNotFoundError(\n"
     "            f\"{load_module} is not bundled with dsmlang\", name=load_module\n"
     "        )\n"
     "    return module\n"
     "    if workspace is None:\n"
     "        workspace = _RUST_WORKSPACE\n")
edit("sglang/srt/rust_extensions/loader.py",
     "def load_rust_extension(\n",
     "# dsmlang: removed from the wheel (overlay/removed.py).\n"
     f"_DSMLANG_REMOVED_EXTENSIONS = frozenset({sorted(RUST_EXTENSIONS_REMOVED)!r})\n"
     "\n"
     "\n"
     "def load_rust_extension(\n")

# ── 5. Audio endpoints: removed ──────────────────────────────────────────
# /v1/audio/transcriptions and the /v1/realtime WebSocket decode uploaded
# audio (soundfile, removed). Image and text only.
HS = "sglang/srt/entrypoints/http_server.py"
edit(HS,
     "from sglang.srt.entrypoints.openai.serving_transcription import (\n"
     "    OpenAIServingTranscription,\n"
     ")\n", "")
edit(HS,
     "    fast_api_app.state.openai_serving_transcription = OpenAIServingTranscription(\n"
     "        _global_state.tokenizer_manager\n"
     "    )\n", "    # dsmlang: no audio transcription endpoints.\n")
text = (ROOT / HS).read_text(encoding="utf-8")
start = text.find('@app.post("/v1/audio/transcriptions")\n')
end = text.find('@app.get("/v1/models", response_class=ORJSONResponse)\n')
if start < 0 or end < 0 or end < start or text.count('@app.post("/v1/audio/transcriptions")') != 1 \
        or text[start:end].count("@app.") != 2:
    fail(f"{HS}: audio endpoint block not found as expected")
else:
    (ROOT / HS).write_text(text[:start] + "# dsmlang: /v1/audio/transcriptions and /v1/realtime removed.\n\n\n"
                           + text[end:], encoding="utf-8")
    ok(f"{HS}: audio endpoints")
for rel in ("sglang/srt/entrypoints/openai/serving_transcription.py",
            "sglang/srt/entrypoints/openai/audio_chunking.py",
            "sglang/srt/entrypoints/openai/streaming_asr.py",
            "sglang/srt/entrypoints/openai/realtime",
            "sglang/srt/entrypoints/openai/transcription_adapters"):
    remove_path(rel)

# ── 6. GGUF, InternVL, ModelScope: removed ───────────────────────────────
# GGUF is one of the quantization methods section 6b removes from the registry.
remove_path("sglang/srt/layers/quantization/gguf.py")
COMMON = "sglang/srt/hf_transformers/common.py"
edit(COMMON, "from sglang.srt.configs.internvl import InternVLChatConfig\n", "")
edit(COMMON, "        InternVLChatConfig,\n", "")
remove_path("sglang/srt/configs/internvl.py")
edit(COMMON,
     'if get_bool_env_var("SGLANG_USE_MODELSCOPE"):\n'
     "    from modelscope import AutoConfig, GenerationConfig\n"
     "else:\n"
     "    from transformers import AutoConfig, GenerationConfig\n",
     "# dsmlang: no ModelScope (SGLANG_USE_MODELSCOPE is refused by dsmlang_policy).\n"
     "from transformers import AutoConfig, GenerationConfig\n")

# ── 6b. Quantization: BF16 and FP8 checkpoints only ─────────────────────
# Qwen4 ships as BF16 (no quantization_config) and FP8 (quant_method "fp8",
# 128x128 weight blocks, dynamic activation scales). The registry keeps Fp8Config
# alone; ModelConfig._verify_quantization then rejects every other
# quant_method a checkpoint or --quantization names ("not supported"), before
# any weight is read. The modules of the other methods are deleted (removed.py,
# DELETED_QUANTIZATION); the ones still imported by FP8 or MoE code stay.
QI = "sglang/srt/layers/quantization/__init__.py"
text = (ROOT / QI).read_text(encoding="utf-8")
start_anchor = "from sglang.srt.layers.quantization.auto_round import AutoRoundConfig\n"
end_anchor = "QUANTIZATION_METHODS = {**BASE_QUANTIZATION_METHODS}\n"
if text.count(start_anchor) != 1 or text.count(end_anchor) != 1 or text.index(start_anchor) > text.index(end_anchor):
    fail(f"{QI}: registry block not found as expected")
else:
    block = text[text.index(start_anchor):text.index(end_anchor)]
    for needle in ("BASE_QUANTIZATION_METHODS: Dict[str, Type[QuantizationConfig]] = {",
                   '    "fp8": Fp8Config,\n', "CPU_QUANTIZATION_METHODS = {"):
        if needle not in block:
            fail(f"{QI}: registry block changed upstream (missing {needle.strip()!r})")
    replacement = (
        "from sglang.srt.layers.quantization.base_config import QuantizationConfig\n"
        "from sglang.srt.layers.quantization.fp8 import Fp8Config\n"
        "from sglang.srt.platforms import current_platform\n"
        "from sglang.srt.utils import cpu_has_amx_support\n"
        "\n"
        "# dsmlang: BF16 (unquantized) and FP8 checkpoints only. Every other\n"
        "# quantization method is removed, so ModelConfig rejects it as unsupported.\n"
        "BASE_QUANTIZATION_METHODS: Dict[str, Type[QuantizationConfig]] = {\n"
        '    "fp8": Fp8Config,\n'
        "}\n"
        "CPU_QUANTIZATION_METHODS = {\n"
        '    "fp8": Fp8Config,\n'
        "}\n"
        "\n")
    (ROOT / QI).write_text(text.replace(block, replacement), encoding="utf-8")
    ok(f"{QI}: registry reduced to fp8")
CH = "sglang/srt/arg_groups/choices.py"
text = (ROOT / CH).read_text(encoding="utf-8")
start_anchor = "QUANTIZATION_CHOICES = [\n"
if text.count(start_anchor) != 1:
    fail(f"{CH}: QUANTIZATION_CHOICES not found")
else:
    i = text.index(start_anchor); j = text.index("\n]\n", i) + 3
    if '    "fp8",' not in text[i:j]:
        fail(f"{CH}: QUANTIZATION_CHOICES no longer lists fp8")
    text = text[:i] + 'QUANTIZATION_CHOICES = [\n    "fp8",  # dsmlang: BF16 and FP8 checkpoints only\n]\n' + text[j:]
    (ROOT / CH).write_text(text, encoding="utf-8")
    ok(f"{CH}: --quantization choices reduced to fp8")
for rel in DELETED_QUANTIZATION:
    remove_path(f"sglang/srt/layers/quantization/{rel}")

# ── 6c. Client media sources: inline only, unless the operator opts in ────
# Upstream lets any API client name a local path / file:// URL (the server
# reads it) and any http(s) URL from any host, private addresses included (the
# server fetches it: SSRF). dsmlang refuses both by default. Media sent inline
# (data: URL or base64) is unaffected; --allow-local-media-files and
# --allowed-media-domains HOST... turn the two sources back on.
MM_FIELDS = "sglang/srt/arg_groups/fields/mm.py"
edit(MM_FIELDS,
     '        "exact hostnames. Redirect destinations are checked against the same "\n'
     '        "allowlist. When unset, remote media from any domain is allowed.",\n',
     '        "exact hostnames. Redirect destinations are checked against the same "\n'
     '        "allowlist. dsmlang: when unset, HTTP(S) media URLs are refused; send "\n'
     '        "media inline (data: URL or base64).",\n')
edit(MM_FIELDS,
     '            help="Allow client media to name local files (paths or file:// URLs). "\n'
     '            "Enabled by default; use --no-allow-local-media-files to reject them.",\n'
     '            action=argparse.BooleanOptionalAction,\n'
     '        ),\n'
     '    ] = True\n',
     '            help="Allow client media to name local files (paths or file:// URLs). "\n'
     '            "dsmlang: disabled by default; --allow-local-media-files permits them.",\n'
     '            action=argparse.BooleanOptionalAction,\n'
     '        ),\n'
     '    ] = False\n')
MEDIA_IO = "sglang/srt/multimodal/media_io.py"
edit(MEDIA_IO,
     "_allow_local_media_files = True\n",
     "# dsmlang: client media may not name local files unless the operator allows it.\n"
     "_allow_local_media_files = False\n")
edit(MEDIA_IO,
     "    allow_local_files: bool = True,\n",
     "    allow_local_files: bool = False,\n")
edit(MEDIA_IO,
     "    hostname = _normalize_media_domain(parsed.hostname)\n"
     "    if _allowed_media_domains and hostname not in _allowed_media_domains:\n",
     "    hostname = _normalize_media_domain(parsed.hostname)\n"
     "    # dsmlang: no allowlist means no remote media (upstream fetched any host,\n"
     "    # private and link-local addresses included).\n"
     "    if not _allowed_media_domains:\n"
     "        raise ValueError(\n"
     '            "Media URLs are refused: dsmlang fetches HTTP(S) media only from "\n'
     '            "hosts given with --allowed-media-domains; send the media inline "\n'
     '            "(data: URL or base64) instead."\n'
     "        )\n"
     "    if hostname not in _allowed_media_domains:\n")

# ── 6d. Client token input: checked, embeddings refused ──────────────────
# A client input_id outside [0, vocab_size) trips a CUDA device-side assert that
# takes the whole server down (CVE-2026-149106; upstream fix #31908 unmerged).
# Client input_embeds are refused outright: Qwen4 serving does not need them,
# and malformed rows crash the scheduler (CVE-2026-149693).
TM = "sglang/srt/managers/tokenizer_manager.py"
edit(TM,
     "    async def _tokenize_one_request(\n",
     "    @staticmethod\n"
     "    def _dsmlang_check_input_ids(input_ids, vocab_size: int) -> None:\n"
     "        # dsmlang: client token ids must index the vocabulary (CVE-2026-149106).\n"
     "        if not isinstance(input_ids, list):\n"
     '            raise ValueError("input_ids must be a flat list of integers.")\n'
     "        for token_id in input_ids:\n"
     "            if type(token_id) is not int:\n"
     '                raise ValueError("input_ids must be a flat list of integers.")\n'
     "            if token_id < 0 or token_id >= vocab_size:\n"
     "                raise ValueError(\n"
     '                    f"input_ids contains out-of-vocabulary token id {token_id}; "\n'
     '                    f"valid range is [0, {vocab_size})."\n'
     "                )\n"
     "\n"
     "    async def _tokenize_one_request(\n")
edit(TM,
     "        if obj.input_embeds is not None:\n"
     "            if not get_memory().disable_radix_cache:\n"
     "                raise ValueError(\n"
     '                    "input_embeds is provided while disable_radix_cache is False. "\n'
     '                    "Please add `--disable-radix-cache` when you launch the server "\n'
     '                    "if you want to use input_embeds as inputs."\n'
     "                )\n"
     "            input_embeds = obj.input_embeds\n"
     "            input_ids = obj.input_ids\n"
     "        elif obj.input_ids is not None:\n"
     "            input_ids = obj.input_ids\n",
     "        if obj.input_embeds is not None:\n"
     "            # dsmlang: client embeddings are not accepted (CVE-2026-149693).\n"
     '            raise ValueError("input_embeds is not supported by dsmlang.")\n'
     "        elif obj.input_ids is not None:\n"
     "            input_ids = obj.input_ids\n"
     "            self._dsmlang_check_input_ids(input_ids, self.model_config.vocab_size)\n")

# ── 7. Models and processors: Qwen4 only ─────────────────────────────────
# The registries import every file in these packages (pkgutil); a file that
# is not there is simply not registered.
for pkg, keep, keep_dirs in (("sglang/srt/models", KEPT_MODELS, KEPT_MODEL_DIRS),
                             ("sglang/srt/multimodal/processors", KEPT_PROCESSORS, ())):
    d = ROOT / pkg
    gone = 0
    for p in sorted(d.iterdir()):
        if p.name in ("__init__.py", "__pycache__"):
            continue
        if p.is_file() and p.suffix == ".py" and p.stem not in keep:
            p.unlink()
            gone += 1
        elif p.is_dir() and p.name not in keep_dirs:
            shutil.rmtree(p)
            gone += 1
    missing = sorted(set(keep) - {p.stem for p in d.glob("*.py")})
    if missing:
        fail(f"{pkg}: kept modules missing upstream: {missing}")
    ok(f"{pkg}: {gone} removed, {len(keep)} kept")
QVL = "sglang/srt/multimodal/processors/qwen_vl.py"
edit(QVL, "from sglang.srt.models.cosmos3 import Cosmos3ForConditionalGeneration\n", "")
edit(QVL, "from sglang.srt.models.interns2_mobius import (\n"
          "    InternS2MobiusForConditionalGeneration,\n"
          ")\n", "")
edit(QVL, "from sglang.srt.models.interns2preview import InternS2PreviewForConditionalGeneration\n", "")
edit(QVL, "from sglang.srt.models.qwen3_omni_moe import Qwen3OmniMoeForConditionalGeneration\n", "")
edit(QVL,
     "        InternS2PreviewForConditionalGeneration,\n"
     "        InternS2MobiusForConditionalGeneration,\n"
     "        Qwen3OmniMoeForConditionalGeneration,\n"
     "        Cosmos3ForConditionalGeneration,\n", "")

# ── 8. Directories outside the server ────────────────────────────────────
for rel in DELETED_DIRS:
    remove_path(rel)

# ── 9. The distribution is "dsmlang" ─────────────────────────────────────
# SGLang reads its own version under the name "sglang" when _version.py is
# missing; installed as dsmlang there is no "sglang" distribution.
renamed = 0
for path in sorted(SG.rglob("*.py")):
    text = path.read_text(encoding="utf-8")
    new, n = re.subn(r'\b(version|metadata|distribution|files|requires|entry_points)\(\s*(["\'])sglang\2',
                     r'\1(\2dsmlang\2', text)
    if n:
        path.write_text(new, encoding="utf-8")
        renamed += n
ok(f"{renamed} metadata lookups of \"sglang\" renamed to \"dsmlang\"")

# ── 10. Distribution metadata ────────────────────────────────────────────
meta_path = DIST_INFO / "METADATA"
new_meta, meta_failures, meta_notes = metadata.rewrite(
    meta_path.read_text(encoding="utf-8"), EXPECTED_VERSION,
    (HERE.parent / "pypi" / "README.md").read_text(encoding="utf-8"), DIST_VERSION)
if meta_failures and "Version" in meta_failures[0]:
    sys.exit(f"[overlay] FAIL {meta_failures[0]}")
meta_path.write_text(new_meta, encoding="utf-8")
for f in meta_failures:
    fail(f)
for n in meta_notes[:-1]:
    print(f"[overlay] note {n}")
ok(meta_notes[-1])

if failures:
    sys.exit(f"[overlay] {len(failures)} step(s) failed")
print("[overlay] done")
