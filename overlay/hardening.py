"""What static_check.py requires of the overlaid tree, beyond the startup path.

An anchor can still match after upstream rearranged the code around it, and
a later edit (or a new upstream file) can bring a removed sink back. These
are checked on the result, independently of how the overlay got there.
"""

MUST_NOT_CONTAIN = {
    # Inter-process messages: no pickle branch, no unrestricted unpickling.
    "sglang/srt/managers/io_struct.py": ["send_pyobj(", "recv_pyobj(", "pickle.loads("],
    "sglang/srt/utils/msgpack_utils.py": ["pickle.Unpickler(", "pickle.loads("],
    # Serialized logit processors.
    "sglang/srt/sampling/custom_logit_processor.py": ["import dill", "dill.loads(", "dill.dumps("],
    # No ModelScope import path.
    "sglang/srt/hf_transformers/common.py": ["from modelscope"],
    # No audio endpoints.
    "sglang/srt/entrypoints/http_server.py": ['@app.post("/v1/audio/', '@app.websocket("/v1/realtime"',
                                             "serving_transcription"],
}

MUST_CONTAIN = {
    "sglang/srt/environ.py": ["    SGLANG_USE_PICKLE_IPC = EnvBool(False)\n"],
    "sglang/srt/managers/io_struct.py": ["_USE_PICKLE_IPC = False\n", "return ipc_loads(obj.data)\n",
                                         "obj = ipc_loads(obj.data)\n"],
    "sglang/srt/utils/msgpack_utils.py": ["unpickler = IpcUnpickler("],
    "sglang/srt/utils/dsmlang_ipc_unpickler.py": ["class IpcUnpickler(SafeUnpickler):"],
    "sglang/srt/server_args.py": ["        check_server_args(self)\n"],
    "sglang/srt/dsmlang_policy.py": ['if get("enable_mis"):', 'if get("enable_lora") or get("lora_paths"):',
                                     'os.environ["FLASHINFER_NO_DOWNLOAD"] = "1"',
                                     "def check_remote_code_dir(", '"SGLANG_USE_PICKLE_IPC"',
                                     '"SGLANG_RUST_SERVER"', 'get("tokenizer_worker_num")',
                                     'get("enable_trace")',
                                     'ALLOWED_QUANTIZATION = frozenset({None, "fp8"})',
                                     'ALLOWED_KV_CACHE_DTYPES = frozenset(',
                                     'check_checkpoint_quantization(get(name), flag)'],
    "sglang/srt/layers/quantization/__init__.py": [
        'BASE_QUANTIZATION_METHODS: Dict[str, Type[QuantizationConfig]] = {\n    "fp8": Fp8Config,\n}'],
    "sglang/srt/arg_groups/choices.py": ['QUANTIZATION_CHOICES = [\n    "fp8",'],
    "sglang/srt/multimodal/media_io.py": ["_allow_local_media_files = False\n",
                                          "    allow_local_files: bool = False,\n",
                                          "    if not _allowed_media_domains:\n        raise ValueError(\n"
                                          '            "Media URLs are refused: dsmlang fetches'],
    "sglang/srt/managers/tokenizer_manager.py": [
        '            raise ValueError("input_embeds is not supported by dsmlang.")\n',
        "            self._dsmlang_check_input_ids(input_ids, self.model_config.vocab_size)\n",
        "            if token_id < 0 or token_id >= vocab_size:\n"],
    "sglang/srt/arg_groups/fields/mm.py": ['"dsmlang: disabled by default; --allow-local-media-files permits them.",\n'
                                           "            action=argparse.BooleanOptionalAction,\n        ),\n    ] = False\n"],
    "sglang/srt/rust_extensions/loader.py": ["_DSMLANG_REMOVED_EXTENSIONS = frozenset(",
                                             "is not bundled with dsmlang"],
}
