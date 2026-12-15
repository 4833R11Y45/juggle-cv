"""End-to-end pipeline with on-disk caching of the inference stage."""

from __future__ import annotations

import logging
import time
from pathlib import Path

from .analysis import AnalysisResult, analyse
from .balls import BallSpec, default_ball
from .cache import inference_key, key_difference
from .config import PipelineConfig
from .inference import FrameData, InferenceEngine
from .overlay import render_video
from .report import write_reports
from .video_io import probe

log = logging.getLogger(__name__)

VIDEO_EXTS = {".mp4", ".mov", ".mkv", ".avi", ".m4v", ".webm", ".mts", ".m2ts", ".ts", ".mpg", ".mpeg"}


def output_dir_for(video: str | Path, out_root: str | Path) -> Path:
    return Path(out_root) / Path(video).stem


def cache_path(out_dir: Path, cfg: PipelineConfig) -> Path:
    # The pretrained profile (the original pipeline) keeps the original name,
    # so existing caches are found.
    prof = "" if cfg.models.profile == "pretrained" else f"{cfg.models.profile}_"
    return out_dir / "cache" / f"frames_{prof}{cfg.models.detector}.npz"


def _say(verbose: bool, msg: str) -> None:
    log.info(msg)
    if verbose:
        print(msg, flush=True)


def run_inference_cached(
    video: str | Path, out_dir: Path, cfg: PipelineConfig, engine: InferenceEngine | None, force: bool = False,
    info=None, verbose: bool = True,
) -> tuple[FrameData, InferenceEngine | None]:  # fmt: skip
    """Load detections from the cache if its key matches this video, these
    model files and this inference configuration; otherwise run inference."""
    cache = cache_path(out_dir, cfg)
    key = inference_key(video, cfg)
    if cache.exists() and not force:
        try:
            fd = FrameData.load(cache)
            if fd.key.get("hash") == key["hash"]:
                _say(verbose, f"cache: reusing {cache} (same video fingerprint, model hashes and inference config)")
                return fd, engine
            _say(verbose, f"cache: not reusing {cache}: {key_difference(fd.key, key)}")
        except (ValueError, KeyError) as exc:
            _say(verbose, f"cache: not reusing {cache}: {exc}")
    elif force:
        _say(verbose, "cache: --force, recomputing inference")
    if engine is None:
        engine = InferenceEngine(cfg)
    fd = engine.run(video, info)
    fd.key = key
    cache.parent.mkdir(parents=True, exist_ok=True)
    tmp = cache.with_suffix(".tmp.npz")
    fd.save(tmp)
    tmp.replace(cache)  # atomic: an interrupted run never leaves a half-written cache
    return fd, engine


def analyze_video(
    video: str | Path,
    out_root: str | Path,
    cfg: PipelineConfig,
    ball: BallSpec | None = None,
    engine: InferenceEngine | None = None,
    force_inference: bool = False,
    render: bool = True,
    verbose: bool = True,
) -> tuple[AnalysisResult, InferenceEngine | None]:
    video = Path(video)
    out_dir = output_dir_for(video, out_root)
    out_dir.mkdir(parents=True, exist_ok=True)
    ball = ball or default_ball()
    info = probe(video)
    if verbose:
        print(info.summary(), flush=True)
    t0 = time.perf_counter()
    fd, engine = run_inference_cached(video, out_dir, cfg, engine, force_inference, info, verbose)
    t1 = time.perf_counter()
    res = analyse(fd, ball, cfg)
    t2 = time.perf_counter()
    write_reports(
        res, out_dir,
        extra={"inference_ms_per_frame": fd.timings_ms, "providers": fd.providers, "analysis_s": round(t2 - t1, 3)},
    )  # fmt: skip
    if render:
        render_video(fd, res, out_dir / f"{video.stem}_analysis.mp4", cfg, info=info)
    log.info("%s: inference %.1fs, analysis %.2fs, total %.1fs", video.name, t1 - t0, t2 - t1, time.perf_counter() - t0)
    return res, engine


def find_videos(folder: str | Path) -> list[Path]:
    return sorted(p for p in Path(folder).iterdir() if p.is_file() and p.suffix.lower() in VIDEO_EXTS)
