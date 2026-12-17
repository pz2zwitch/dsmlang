"""dsmlang: the only unpickler SGLang's inter-process messages go through.

Installed as sglang/srt/utils/dsmlang_ipc_unpickler.py by the overlay.

Upstream sends tokenizer <-> scheduler <-> detokenizer messages with ZMQ
send_pyobj / recv_pyobj (pickle) by default (SGLANG_USE_PICKLE_IPC=True).
dsmlang removes that branch: every message is msgpack (msgspec). A few fields
msgpack cannot carry are still pickled inside a message (PickleWrapper, and
the object-typed values of multimodal items). Those are decoded here, with
upstream's SafeUnpickler allowlist plus the exact classes those fields hold on
dsmlang's path. Anything else raises instead of being imported, so a class
missing from the list fails loudly in testing rather than widening the
surface silently.
"""
from __future__ import annotations

import io

from sglang.srt.utils.serialization import SafeUnpickler

# Classes and functions the pickled IPC fields hold for Qwen4 image + text at
# TP1 / TP2 (recorded from the msgpack IPC tests; extend only with data
# containers, never with a module that can run code on construction).
_IPC_GLOBALS = frozenset({
    # numpy arrays and scalars inside multimodal model_specific_data.
    ("numpy", "dtype"),
    ("numpy", "ndarray"),
    ("numpy.core.multiarray", "_reconstruct"),
    ("numpy.core.multiarray", "scalar"),
    ("numpy._core.multiarray", "_reconstruct"),
    ("numpy._core.multiarray", "scalar"),
    # Request timing carried from the API server to the scheduler.
    ("sglang.srt.observability.req_time_stats", "APIServerReqTimeStats"),
    ("sglang.srt.observability.req_time_stats", "SchedulerReqTimeStats"),
    ("sglang.srt.observability.req_time_stats", "SchedulerOutputTimeStats"),
    ("sglang.srt.observability.req_time_stats", "RequestStage"),
    ("sglang.srt.observability.req_time_stats", "RequestStageConfig"),
    # Image features handed to the scheduler through CUDA IPC / VMM pools.
    ("sglang.srt.multimodal.transport.cuda_ipc", "CudaIpcTensorTransportProxy"),
    ("sglang.srt.multimodal.transport.cuda_vmm", "CudaVmmTensorTransportProxy"),
    ("sglang.srt.multimodal.transport.cuda_vmm", "CudaVmmPackedTensorTransportProxy"),
    ("sglang.srt.multimodal.transport.cuda_vmm", "_CudaVmmPackedTransportOwner"),
    ("sglang.srt.multimodal.modality", "Modality"),
})


class IpcUnpickler(SafeUnpickler):
    ALLOWED_GLOBALS = SafeUnpickler.ALLOWED_GLOBALS | _IPC_GLOBALS

    def find_class(self, module, name):
        try:
            return super().find_class(module, name)
        except RuntimeError as e:
            raise RuntimeError(
                f"dsmlang: {module}.{name} is not allowed in an IPC message; "
                "if this is a plain data container on a supported path, add it "
                "to dsmlang_ipc_unpickler._IPC_GLOBALS"
            ) from e


def ipc_loads(data) -> object:
    """pickle.loads for IPC payloads, restricted to the allowlist."""
    return IpcUnpickler(io.BytesIO(bytes(data))).load()
