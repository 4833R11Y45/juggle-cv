"""Cache keys and path resolution.

The inference cache is only valid for the exact input file, the exact model
files and the configuration that affects inference. Its key is a hash of:

* a fingerprint of the video file: size, modification time and SHA-256 of
  three bounded byte samples (start, middle, end), so a different file with
  the same name never matches, while hashing stays fast for large files;
* the SHA-256 of each model file;
* the configuration sections that change what inference produces
  (models, detection, tracking, camera).

Analysis and rendering are not cached: they are recomputed on every run, so
changes to their configuration always take effect.
"""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import asdict
from functools import lru_cache
from pathlib import Path

from .config import PipelineConfig

SAMPLE_BYTES = 1 << 20  # bytes hashed at each of start, middle and end of the video
MODELS_ENV = "JUGGLE_CV_MODELS"
DOWNLOAD_HINT = "python scripts/download_models.py --all"
REPO_ROOT = Path(__file__).resolve().parents[2]  # src/juggle_cv/cache.py -> repository root


def video_fingerprint(path: str | Path) -> dict:
    p = Path(path)
    st = p.stat()
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for off in sorted({0, max(0, st.st_size // 2 - SAMPLE_BYTES // 2), max(0, st.st_size - SAMPLE_BYTES)}):
            fh.seek(off)
            h.update(fh.read(SAMPLE_BYTES))
    return {"size": st.st_size, "mtime_ns": st.st_mtime_ns, "sample_sha256": h.hexdigest()}


@lru_cache(maxsize=16)
def _file_sha256(path: str, size: int, mtime_ns: int) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 22), b""):
            h.update(block)
    return h.hexdigest()


def file_sha256(path: str | Path) -> str:
    st = Path(path).stat()
    return _file_sha256(str(Path(path).resolve()), st.st_size, st.st_mtime_ns)


def resolve_relative(path: str | Path) -> Path:
    """A relative path is tried against the working directory, then against
    the repository root, so the CLI works from any directory."""
    p = Path(path)
    if p.is_absolute() or p.exists():
        return p
    alt = REPO_ROOT / p
    return alt if alt.exists() else p


def model_dir(cfg: PipelineConfig) -> Path:
    """Model folder: $JUGGLE_CV_MODELS, else ``cfg.models.model_dir`` resolved
    with :func:`resolve_relative`."""
    env = os.environ.get(MODELS_ENV)
    return Path(env) if env else resolve_relative(cfg.models.model_dir)


def model_paths(cfg: PipelineConfig) -> dict[str, Path]:
    d = model_dir(cfg)
    paths = {"detector": d / f"{cfg.models.detector}.onnx", "pose": d / f"{cfg.models.pose}.onnx"}
    if cfg.models.person_detector:
        paths["person_detector"] = d / f"{cfg.models.person_detector}.onnx"
    missing = [str(p) for p in paths.values() if not p.exists()]
    if missing:
        raise FileNotFoundError(
            f"model file(s) not found: {', '.join(missing)}. Download them with `{DOWNLOAD_HINT}` "
            f"(from the repository root), or point ${MODELS_ENV} or --models at the folder that holds them."
        )
    return paths


COCO_CLASSES = {"person": 0, "ball": 32}


def _models_key(cfg: PipelineConfig) -> dict:
    m = {"detector": cfg.models.detector, "pose": cfg.models.pose}
    # The class mapping changes what inference produces; it is left out when
    # it is the COCO default so caches written before profiles existed stay
    # valid. Device and thread count do not change the outputs' meaning.
    if dict(cfg.models.detector_classes) != COCO_CLASSES:
        m["detector_classes"] = dict(sorted(cfg.models.detector_classes.items()))
    if cfg.models.person_detector:
        m["person_detector"] = cfg.models.person_detector
        m["person_detector_classes"] = dict(sorted(person_classes(cfg).items()))
    return m


def person_classes(cfg: PipelineConfig) -> dict[str, int]:
    """Class indices of the person detector (the main detector's when not set)."""
    return dict(cfg.models.person_detector_classes or cfg.models.detector_classes)


def inference_key(video: str | Path, cfg: PipelineConfig) -> dict:
    """Everything the inference output depends on, plus its combined hash."""
    parts = {
        "video": video_fingerprint(video),
        "models": {k: file_sha256(p) for k, p in model_paths(cfg).items()},
        "config": {
            "models": _models_key(cfg),
            "detection": asdict(cfg.detection),
            "tracking": asdict(cfg.tracking),
            "camera": asdict(cfg.camera),
        },
    }
    if cfg.person.propagate:  # left out when off, so older caches stay valid
        parts["config"]["person"] = asdict(cfg.person)
    parts["hash"] = hashlib.sha256(json.dumps(parts, sort_keys=True).encode()).hexdigest()
    return parts


def key_difference(old: dict | None, new: dict) -> str:
    """Human-readable reason why a cache key does not match."""
    if not old:
        return "cache has no key (written by an older version)"
    reasons = []
    if old.get("video") != new["video"]:
        reasons.append("input video differs (size, time stamp or content)")
    if old.get("models") != new["models"]:
        reasons.append("model files differ")
    for sec, val in new["config"].items():
        if old.get("config", {}).get(sec) != val:
            reasons.append(f"config section '{sec}' differs")
    return "; ".join(reasons) or "key differs"
