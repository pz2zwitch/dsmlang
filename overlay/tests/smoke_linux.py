"""Install-and-import smoke test for a dsmlang wheel, on Linux x86_64 without a GPU.

    python overlay/tests/smoke_linux.py --remote-code <dir with the 4 reviewed Qwen4 .py files> \\
        --third-party <work-dir>/third-party-imports.json

Run inside an environment where the wheel and requirements-hashes.txt are
installed (overlay/tests/smoke_docker.sh does that in a container). Checks
what can be checked without a GPU: the startup modules import with only the
declared dependencies, both registries load, the removed features stay
removed, and the start-up policy refuses what it should. Running a model is
the GPU validation's job.
"""
from __future__ import annotations

import argparse
import importlib
import importlib.metadata as md
import json
import os
import pickle
import shutil
import subprocess
import sys
import tempfile
import traceback
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--remote-code", type=Path, required=True)
ap.add_argument("--third-party", type=Path, required=True,
                help="static_check.py --third-party output for the same tree")
args = ap.parse_args()

results: list[tuple[str, bool, str]] = []


def check(name):
    def deco(fn):
        try:
            detail = fn() or ""
            results.append((name, True, str(detail)))
        except Exception as e:  # noqa: BLE001 - report every failure
            results.append((name, False, f"{type(e).__name__}: {e}\n{traceback.format_exc(limit=4)}"))
        return fn
    return deco


@check("distribution metadata")
def _():
    v = md.version("dsmlang")
    try:
        md.version("sglang")
        raise AssertionError("an 'sglang' distribution is installed too")
    except md.PackageNotFoundError:
        pass
    import re
    import sglang
    # X.Y.Z (upstream's) or X.Y.Z.N, N >= 1 (overlay/metadata.py)
    m = re.fullmatch(r"((0|[1-9][0-9]*)(\.(0|[1-9][0-9]*)){2})(\.[1-9][0-9]*)?", v)
    assert m, f"dsmlang version {v!r}"
    # sglang.__version__ stays upstream's: the code is that release's.
    assert sglang.__version__ == m.group(1), f"sglang.__version__ {sglang.__version__!r} is not upstream of {v!r}"
    return f"dsmlang {v}, sglang.__version__ {sglang.__version__}"


@check("removed distributions are absent")
def _():
    present = []
    for mod in ("dill", "soundfile", "torchaudio", "torchcodec", "gguf", "sentencepiece", "grpc",
                "modelscope", "outlines", "mistral_common", "timm", "numba", "IPython", "datasets"):
        try:
            importlib.import_module(mod)
            present.append(mod)
        except ImportError:
            pass
    assert not present, f"installed although removed: {present}"


# Imported at module level only on another platform: under `if _is_hip:`,
# `if _is_npu:`, `if _is_musa:`, `if _is_mlu:` or on macOS (MLX).
PLATFORM_ONLY = {"aiter", "mlx", "sgl_kernel_npu", "torch_npu", "torch_mlu_ops", "flash_attn_interface"}


@check("every third-party package the startup path imports is installed")
def _():
    import importlib.util
    wanted = json.loads(args.third_party.read_text())
    missing = {m: where for m, where in wanted.items()
               if m not in PLATFORM_ONLY and importlib.util.find_spec(m) is None}
    assert not missing, f"not installed: {missing}"
    return f"{len(wanted) - len(PLATFORM_ONLY & set(wanted))} packages present"


STARTUP = [
    "sglang.cli.main",
    "sglang.launch_server",
    "sglang.srt.server_args",
    "sglang.srt.entrypoints.http_server",
    "sglang.srt.entrypoints.engine",
    "sglang.srt.entrypoints.openai.serving_chat",
    "sglang.srt.entrypoints.openai.serving_responses",
    "sglang.srt.managers.tokenizer_manager",
    "sglang.srt.managers.detokenizer_manager",
    "sglang.srt.managers.scheduler",
    "sglang.srt.managers.multimodal_processor",
    "sglang.srt.model_executor.model_runner",
    "sglang.srt.hf_transformers.config",
    "sglang.srt.function_call.function_call_parser",
    "sglang.srt.parser.reasoning_parser",
    "sglang.srt.dsmlang_policy",
    "sglang.srt.utils.dsmlang_ipc_unpickler",
]
for _mod in STARTUP:
    check(f"import {_mod}")(lambda m=_mod: importlib.import_module(m) and None)


@check("model registry: every shipped model imports")
def _():
    from sglang.srt.models.registry import import_model_classes
    archs = import_model_classes("sglang.srt.models", strict=True)
    assert "Qwen4ExpForConditionalGeneration" in archs, sorted(archs)
    return f"{len(archs)} architectures: {sorted(archs)}"


@check("multimodal processors: qwen_vl registered for Qwen4")
def _():
    from sglang.srt.managers.multimodal_processor import PROCESSOR_MAPPING, import_processors
    import_processors("sglang.srt.multimodal.processors")
    names = {k.__name__: v.__name__ for k, v in PROCESSOR_MAPPING.items()}
    assert names.get("Qwen4ExpForConditionalGeneration"), names
    return f"{len(names)} mapped"


@check("Qwen4 config: qwen4_moe checkpoint config loads as Qwen4-Exp")
def _():
    from sglang.srt.configs.qwen4_exp import normalize_qwen4_config_dict
    cfg = json.loads((args.remote_code.parent / "hf-Qwen4-35B-A3B-config.json").read_text())
    out = normalize_qwen4_config_dict(cfg)
    assert out and out.get("model_type"), out
    return f"model_type {cfg['model_type']} -> {out['model_type']}"


@check("Qwen4 parsers registered")
def _():
    from sglang.srt.function_call.function_call_parser import FunctionCallParser
    from sglang.srt.parser.reasoning_parser import ReasoningParser
    assert "qwen4" in FunctionCallParser.ToolCallParserEnum, sorted(FunctionCallParser.ToolCallParserEnum)
    assert "qwen4" in ReasoningParser.DetectorMap, sorted(ReasoningParser.DetectorMap)


@check("IPC: msgpack only, allowlisted pickle fields round-trip")
def _():
    from sglang.srt.managers import io_struct
    from sglang.srt.observability.req_time_stats import APIServerReqTimeStats
    assert io_struct._USE_PICKLE_IPC is False
    stats = APIServerReqTimeStats()
    back = io_struct.unwrap_from_pickle(io_struct.wrap_as_pickle(stats))
    assert type(back) is APIServerReqTimeStats


@check("IPC: a pickled callable is refused")
def _():
    from sglang.srt.managers import io_struct

    class Evil:
        def __reduce__(self):
            return (os.system, ("echo pwned",))

    try:
        io_struct.unwrap_from_pickle(io_struct.PickleWrapper(pickle.dumps(Evil())))
    except RuntimeError as e:
        assert "not allowed in an IPC message" in str(e), e
        return "refused"
    raise AssertionError("os.system was unpickled")


@check("Rust extensions: removed ones refused, mem_cache loads")
def _():
    from sglang.srt.rust_extensions import load_rust_extension
    for name in ("_server", "_grpc", "_bench", "_multimodal"):
        try:
            load_rust_extension(f"sglang.srt.rust_extensions.{name}")
            raise AssertionError(f"{name} loaded")
        except ModuleNotFoundError:
            pass
    from sglang.srt.mem_cache.rust_tree_core import extension
    return f"mem_cache: {extension.bindings.__name__} from {extension.bindings.__file__}"


@check("custom logit processors refused")
def _():
    from sglang.srt.sampling.custom_logit_processor import CustomLogitProcessor
    try:
        CustomLogitProcessor.from_str('{"callable": "00"}')
    except ValueError as e:
        return str(e)
    raise AssertionError("deserialized a custom logit processor")


def fake_checkpoint(model_type: str, extra: str | None = None, tamper: bool = False,
                    quant: dict | None = None) -> str:
    d = Path(tempfile.mkdtemp())
    config = {"model_type": model_type}
    if quant is not None:
        config["text_config"] = {"quantization_config": quant}
    (d / "config.json").write_text(json.dumps(config))
    for f in args.remote_code.glob("*.py"):
        shutil.copy(f, d / f.name)
    if extra:
        (d / extra).write_text("print('hi')\n")
    if tamper:
        p = d / "tokenization_qwen4.py"
        p.write_text(p.read_text() + "\n# changed\n")
    return str(d)


@check("policy: trust_remote_code")
def _():
    from types import SimpleNamespace as NS

    from sglang.srt.dsmlang_policy import DsmlangPolicyError, check_server_args
    base = dict(disaggregation_mode="null", enable_custom_logit_processor=False, grpc_port=None,
                grpc_mode=None, trust_remote_code=True, tokenizer_path=None)
    check_server_args(NS(model_path=fake_checkpoint("qwen4_moe"), **base))  # accepted
    fp8_block = {"quant_method": "fp8", "weight_block_size": [128, 128]}
    check_server_args(NS(model_path=fake_checkpoint("qwen4_moe", quant=fp8_block), quantization="fp8",
                         speculative_draft_model_quantization="fp8",
                         kv_cache_dtype="fp8_e4m3", **base))  # FP8 accepted
    plain = {**base, "trust_remote_code": False}
    refused = {
        "other model type": NS(model_path=fake_checkpoint("llama"), **base),
        "unreviewed file": NS(model_path=fake_checkpoint("qwen4_moe", extra="modeling_x.py"), **base),
        "changed file": NS(model_path=fake_checkpoint("qwen4_moe", tamper=True), **base),
        "hub id": NS(model_path="Qwen/Qwen4-35B-A3B", **base),
        "disaggregation": NS(model_path="x", **{**base, "trust_remote_code": False,
                                                "disaggregation_mode": "prefill"}),
        "custom logit processor": NS(model_path="x", **{**base, "trust_remote_code": False,
                                                        "enable_custom_logit_processor": True}),
        "tokenizer workers": NS(model_path="x", tokenizer_worker_num=2,
                                **{**base, "trust_remote_code": False}),
        "tracing": NS(model_path="x", enable_trace=True, **{**base, "trust_remote_code": False}),
        "multi-item scoring": NS(model_path="x", enable_mis=True, **plain),
        "LoRA": NS(model_path="x", enable_lora=True, **plain),
        "LoRA paths": NS(model_path="x", lora_paths=["a=/tmp/a"], **plain),
        "--quantization awq": NS(model_path="x", quantization="awq", **plain),
        "--quantization modelopt_fp4": NS(model_path="x", quantization="modelopt_fp4", **plain),
        "draft quantization": NS(model_path="x", speculative_draft_model_quantization="w8a8_int8",
                                 **plain),
        "--kv-cache-dtype nvfp4": NS(model_path="x", kv_cache_dtype="nvfp4", **plain),
        "AWQ checkpoint": NS(model_path=fake_checkpoint("qwen4_moe", quant={"quant_method": "awq"}),
                             **base),
        "compressed-tensors checkpoint": NS(
            model_path=fake_checkpoint("qwen4_moe", quant={"quant_method": "compressed-tensors"}),
            **base),
    }
    for what, a in refused.items():
        try:
            check_server_args(a)
            raise AssertionError(f"accepted: {what}")
        except DsmlangPolicyError:
            pass
    return f"accepted the reviewed checkpoint, refused {len(refused)} cases"


@check("JSON: meteorjson in place of orjson")
def _():
    import importlib.util

    import numpy as np

    from sglang.srt.utils.json_response import ORJSONResponse, dumps_json, orjson_import_is_safe
    assert importlib.util.find_spec("orjson") is None, "orjson is installed"
    assert orjson_import_is_safe()
    out = dumps_json({1: np.float32(0.5), "a": np.arange(3)})
    assert out == b'{"1":0.5,"a":[0,1,2]}', out
    body = ORJSONResponse({"x": np.int64(7)}).body
    assert body == b'{"x":7}', body
    return "orjson absent; numpy and non-string keys serialize"


@check("quantization registry: fp8 only")
def _():
    from sglang.srt.arg_groups.choices import QUANTIZATION_CHOICES
    from sglang.srt.layers.quantization import QUANTIZATION_METHODS, get_quantization_config
    assert set(QUANTIZATION_METHODS) == {"fp8"}, sorted(QUANTIZATION_METHODS)
    assert QUANTIZATION_CHOICES == ["fp8"], QUANTIZATION_CHOICES
    for method in ("awq", "gptq", "modelopt_fp4", "compressed-tensors", "mxfp4"):
        try:
            get_quantization_config(method)
            raise AssertionError(f"{method} accepted")
        except ValueError:
            pass
    return "registry and --quantization choices: fp8"


@check("policy: environment")
def _():
    from sglang.srt.dsmlang_policy import DsmlangPolicyError, check_environment
    for var in ("SGLANG_USE_PICKLE_IPC", "SGLANG_RUST_SERVER", "SGLANG_USE_MODELSCOPE"):
        os.environ[var] = "1"
        try:
            check_environment()
            raise AssertionError(f"{var}=1 accepted")
        except DsmlangPolicyError:
            pass
        finally:
            del os.environ[var]
    check_environment()
    assert os.environ["FLASHINFER_NO_DOWNLOAD"] == "1"


@check("policy reads real ServerArgs fields")
def _():
    # The policy reads settings by name with a default; a name ServerArgs does
    # not have would make its check pass silently.
    import inspect
    import re
    import sglang.srt.dsmlang_policy as pol
    from sglang.srt.server_args import ServerArgs
    names = sorted(set(re.findall(r'\bget\("(\w+)"', inspect.getsource(pol.check_server_args))))
    assert len(names) >= 10, names
    args = ServerArgs(model_path="x")
    missing = [n for n in names if not hasattr(args, n)]
    assert not missing, f"ServerArgs has no field(s) {missing}"
    return f"{len(names)} fields: {', '.join(names)}"


@check("client tokens: input_ids checked, input_embeds refused")
def _():
    import inspect
    from sglang.srt.managers.tokenizer_manager import TokenizerManager as TM
    TM._dsmlang_check_input_ids([0, 5, 99], 100)
    for bad in ([100], [-1], [1, 2**31], [1.0], [[1]], "12"):
        try:
            TM._dsmlang_check_input_ids(bad, 100)
            raise AssertionError(f"accepted {bad!r}")
        except ValueError:
            pass
    src = inspect.getsource(TM._tokenize_one_request)
    assert 'raise ValueError("input_embeds is not supported by dsmlang.")' in src
    assert "self._dsmlang_check_input_ids(input_ids, self.model_config.vocab_size)" in src
    return "out-of-vocabulary, negative and non-integer ids refused"


@check("client media: inline only by default")
def _():
    import tempfile
    from PIL import Image
    from sglang.srt.arg_groups.fields.mm import Mm
    from sglang.srt.multimodal import media_io as mio
    assert Mm().allow_local_media_files is False and list(Mm().allowed_media_domains) == []
    assert mio.media_url_security_config()[0] == [] and mio.media_url_security_config()[3] is False
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "x.png")
        Image.new("RGB", (4, 4), "red").save(path)
        for ref in (path, "file://" + path):
            try:
                mio.get_image_bytes(ref)
                raise AssertionError(f"local media {ref!r} was read")
            except ValueError as e:
                assert "not allowed" in str(e), e
        try:
            mio.get_image_bytes("http://169.254.169.254/latest/meta-data/x.png")
            raise AssertionError("a media URL was fetched with no allowlist")
        except ValueError as e:
            assert "Media URLs are refused" in str(e), e
        import base64, io
        buf = io.BytesIO(); Image.new("RGB", (4, 4), "red").save(buf, format="PNG")
        assert mio.get_image_bytes("data:image/png;base64," + base64.b64encode(buf.getvalue()).decode())
        # Operator opt-in turns each source back on, and the allowlist still binds.
        mio.configure_media_url_security(["example.com"], allow_local_files=True)
        try:
            assert mio.get_image_bytes(path)
            mio._assert_media_url_allowed("https://example.com/a.png")
            try:
                mio._assert_media_url_allowed("http://169.254.169.254/a.png")
                raise AssertionError("allowlist did not bind")
            except ValueError as e:
                assert "not allowed" in str(e), e
        finally:
            mio.configure_media_url_security()
    assert mio.media_url_security_config()[3] is False
    return "local paths and http(s) URLs refused; data: URLs accepted; opt-in flags work"


@check("CLI: sglang serve --help")
def _():
    r = subprocess.run([shutil.which("sglang") or "sglang", "serve", "--help"],
                       capture_output=True, text=True, timeout=600)
    assert r.returncode == 0, r.stderr[-2000:]
    return f"{len(r.stdout.splitlines())} lines of help"


ok = sum(1 for _, passed, _ in results if passed)
for name, passed, detail in results:
    print(f"[{'PASS' if passed else 'FAIL'}] {name}" + (f" — {detail.splitlines()[0][:200]}" if detail else ""))
    if not passed:
        print("       " + "\n       ".join(detail.splitlines()[1:]))
print(f"smoke: {ok}/{len(results)} passed")
sys.exit(0 if ok == len(results) else 1)
