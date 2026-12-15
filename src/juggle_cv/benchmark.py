"""Speed benchmark: per-stage milliseconds and end-to-end FPS per device.

Runs the inference stage on the first N frames of a video once per device
(after one warm-up frame), then times the physics/attribution stage and the
overlay renderer on the result. Numbers depend on the machine; the README
quotes the ones measured on the development laptop.
"""

from __future__ import annotations

import platform
import resource
import time
from copy import deepcopy
from pathlib import Path

import onnxruntime as ort

from .analysis import analyse
from .balls import default_ball
from .cache import model_paths
from .config import PipelineConfig
from .inference import InferenceEngine
from .overlay import OverlayRenderer
from .video_io import probe, read_frames


def _cpu_name() -> str:
    try:
        with open("/proc/cpuinfo", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or "unknown"


def run_benchmark(video: str, cfg: PipelineConfig, frames: int, devices: list[str]) -> dict:
    info = probe(video)
    report: dict = {
        "video": video,
        "resolution": f"{info.width}x{info.height}",
        "frames": frames,
        "cpu": _cpu_name(),
        "onnxruntime": ort.__version__,
        "available_providers": ort.get_available_providers(),
        "profile": cfg.models.profile,
        "detector": cfg.models.detector,
        "pose": cfg.models.pose,
        "threads": cfg.models.threads or "runtime default",
        "model_file_mb": {k: round(Path(p).stat().st_size / 1e6, 1) for k, p in model_paths(cfg).items()},
        "devices": {},
    }
    # Decoding alone, for reference (the stage table includes it as well).
    t0 = time.perf_counter()
    n_dec = sum(1 for _ in read_frames(video, frames, info))
    report["decode_only_ms_per_frame"] = round(1000 * (time.perf_counter() - t0) / max(n_dec, 1), 2)
    fd = None
    for dev in devices:
        c = deepcopy(cfg)
        c.models.device = dev
        engine = InferenceEngine(c)
        engine.run(video, info, max_frames=2, progress=False)  # warm-up (CUDA init, cuDNN autotune)
        t0 = time.perf_counter()
        fd = engine.run(video, info, max_frames=frames, progress=False)
        wall = time.perf_counter() - t0
        stages = {
            k: round(v, 2)
            for k, v in fd.timings_ms.items()
            if k not in ("frames", "frames_inferred", "person_detect_calls") and isinstance(v, (int, float))
        }
        report["devices"][dev] = {
            "providers_used": engine.providers,
            "stage_ms_per_frame": stages,
            "inference_fps": round(fd.num_frames / wall, 2),
            "person_detect_calls": fd.timings_ms.get("person_detect_calls", fd.num_frames),
        }
    if fd is not None:
        t0 = time.perf_counter()
        res = analyse(fd, default_ball(), cfg)
        t_an = time.perf_counter() - t0
        renderer = OverlayRenderer(fd, res, cfg)
        t0 = time.perf_counter()
        n = 0
        for fr in read_frames(video, frames, info):
            renderer.draw(fr.image, fr.index)
            n += 1
        t_draw = time.perf_counter() - t0
        report["analysis_ms_total"] = round(1000 * t_an, 1)
        report["overlay_draw_ms_per_frame_incl_decode"] = round(1000 * t_draw / max(n, 1), 2)
    # Peak resident memory of this process (Linux reports kB). It includes
    # every device run above, so benchmark one profile per process to compare.
    report["peak_rss_mb"] = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1)
    return report
