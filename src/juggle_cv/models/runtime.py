"""ONNX Runtime session factory with CUDA -> CPU fallback."""

from __future__ import annotations

import logging
from functools import lru_cache

import onnxruntime as ort

log = logging.getLogger(__name__)


@lru_cache(maxsize=1)
def _preload_cuda() -> None:
    # onnxruntime-gpu >= 1.21 can load the CUDA/cuDNN libraries installed as
    # pip wheels (nvidia-*-cu12); without this the CUDA provider silently fails
    # to load on machines without a system-wide CUDA toolkit.
    preload = getattr(ort, "preload_dlls", None)
    if preload is not None:
        try:
            preload()
        except Exception as exc:  # pragma: no cover - depends on host
            log.debug("preload_dlls failed: %s", exc)


def available_providers(device: str = "auto") -> list[str]:
    avail = ort.get_available_providers()
    if device == "cpu":
        return ["CPUExecutionProvider"]
    if "CUDAExecutionProvider" in avail:
        return ["CUDAExecutionProvider", "CPUExecutionProvider"]
    if device == "cuda":
        log.warning("CUDA requested but CUDAExecutionProvider is unavailable; using CPU")
    return ["CPUExecutionProvider"]


def create_session(model_path: str, device: str = "auto", threads: int = 0) -> ort.InferenceSession:
    providers = available_providers(device)
    if "CUDAExecutionProvider" in providers:
        _preload_cuda()
    opts = ort.SessionOptions()
    if threads > 0:  # emulate a device with fewer cores; 0 keeps the runtime default
        opts.intra_op_num_threads = threads
        opts.inter_op_num_threads = 1
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    opts.log_severity_level = 3
    try:
        sess = ort.InferenceSession(model_path, sess_options=opts, providers=providers)
    except Exception as exc:  # pragma: no cover - depends on host
        log.warning("Falling back to CPU for %s: %s", model_path, exc)
        sess = ort.InferenceSession(model_path, sess_options=opts, providers=["CPUExecutionProvider"])
    used = sess.get_providers()
    if providers[0] == "CUDAExecutionProvider" and used[0] != "CUDAExecutionProvider":
        log.warning("CUDA provider failed to initialise for %s; running on CPU", model_path)
    return sess
