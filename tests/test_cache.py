"""Inference cache key: input content, model files and inference config."""

from __future__ import annotations

import os

import pytest

from juggle_cv import cache
from juggle_cv.config import PipelineConfig


@pytest.fixture
def models(tmp_path, monkeypatch):
    d = tmp_path / "models"
    d.mkdir()
    cfg = PipelineConfig()
    for name in (cfg.models.detector, cfg.models.pose):
        (d / f"{name}.onnx").write_bytes(b"model " + name.encode())
    monkeypatch.setenv(cache.MODELS_ENV, str(d))
    return d


def _video(path, payload: bytes, mtime: int = 1_700_000_000):
    path.write_bytes(payload)
    os.utime(path, ns=(mtime * 10**9, mtime * 10**9))
    return path


def test_same_inputs_same_key(tmp_path, models):
    v = _video(tmp_path / "clip.mp4", b"a" * 5000)
    assert cache.inference_key(v, PipelineConfig())["hash"] == cache.inference_key(v, PipelineConfig())["hash"]


def test_different_file_same_name_and_size_changes_key(tmp_path, models):
    cfg = PipelineConfig()
    v = _video(tmp_path / "clip.mp4", b"a" * 5000)
    k1 = cache.inference_key(v, cfg)
    _video(v, b"b" * 5000)  # same name, size and time stamp, other content
    k2 = cache.inference_key(v, cfg)
    assert k1["hash"] != k2["hash"]
    assert "input video differs" in cache.key_difference(k1, k2)


def test_inference_config_changes_key_but_analysis_config_does_not(tmp_path, models):
    v = _video(tmp_path / "clip.mp4", b"a" * 5000)
    base = cache.inference_key(v, PipelineConfig())
    cfg = PipelineConfig()
    cfg.detection.ball_score = cfg.detection.ball_score + 0.05
    changed = cache.inference_key(v, cfg)
    assert changed["hash"] != base["hash"]
    assert "detection" in cache.key_difference(base, changed)
    cfg2 = PipelineConfig()
    cfg2.physics.inlier_tol_diameters += 0.1  # analysis only: re-run, never cached
    assert cache.inference_key(v, cfg2)["hash"] == base["hash"]


def test_model_file_change_changes_key(tmp_path, models):
    v = _video(tmp_path / "clip.mp4", b"a" * 5000)
    k1 = cache.inference_key(v, PipelineConfig())
    det = models / f"{PipelineConfig().models.detector}.onnx"
    det.write_bytes(b"other weights")
    k2 = cache.inference_key(v, PipelineConfig())
    assert k1["hash"] != k2["hash"]
    assert "model files differ" in cache.key_difference(k1, k2)


def test_missing_models_error_names_download_command(tmp_path, monkeypatch):
    monkeypatch.setenv(cache.MODELS_ENV, str(tmp_path / "nowhere"))
    with pytest.raises(FileNotFoundError, match="download_models.py"):
        cache.model_paths(PipelineConfig())
