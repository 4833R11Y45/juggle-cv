"""Causal prediction and overlay arc modes, on synthetic data."""

from __future__ import annotations

import numpy as np
import pytest

from juggle_cv.analysis import analyse
from juggle_cv.balls import BallSpec
from juggle_cv.config import PipelineConfig
from juggle_cv.overlay import OverlayRenderer
from juggle_cv.physics import DEFAULT_NOISE_DIAMETERS, Track
from juggle_cv.prediction import causal_fit, crossing_time

from .synthetic import BALL_D_M, frame_times, make_frame_data, make_juggle

BALL = BallSpec("test", BALL_D_M, BALL_D_M * 0.986, BALL_D_M * 1.014, "synthetic")


@pytest.fixture(scope="module")
def scene():
    truth, pos = make_juggle(n_touches=6, d_px=60.0, seed=3)
    times = frame_times(60.0, truth.contact_t[-1] + 0.5)
    fd = make_frame_data(times, pos, 60.0)
    return truth, fd, analyse(fd, BALL, PipelineConfig())


def _flight(res):
    return next(s for s in res.physics.segments if s.kind == "flight" and s.idx.size > 10)


def test_causal_fit_ignores_future_samples(scene):
    _, _, res = scene
    tr, seg = res.physics.track, _flight(res)
    t_mid = float(tr.t[seg.idx[seg.idx.size // 2]])
    a = causal_fit(tr, seg, t_mid, BALL_D_M, res.physics.g_rel_global, DEFAULT_NOISE_DIAMETERS)
    y = tr.y.copy()
    later = seg.idx[tr.t[seg.idx] > t_mid]
    y[later] += 500.0  # corrupt the future
    tr2 = Track(tr.t, tr.x, y, tr.d, tr.frame)
    b = causal_fit(tr2, seg, t_mid, BALL_D_M, res.physics.g_rel_global, DEFAULT_NOISE_DIAMETERS)
    assert np.allclose(a.fit.cy, b.fit.cy) and a.t_last <= t_mid


def test_too_few_samples_gives_no_prediction(scene):
    _, _, res = scene
    tr, seg = res.physics.track, _flight(res)
    assert causal_fit(tr, seg, float(tr.t[seg.idx[1]]), BALL_D_M, None, DEFAULT_NOISE_DIAMETERS) is None


def test_crossing_time_is_on_the_descending_branch(scene):
    _, _, res = scene
    seg = _flight(res)
    t_ap = seg.fit.apex_time()
    y_launch = float(seg.fit.pos(seg.t_first)[1])
    tc = crossing_time(seg.fit, y_launch, seg.t_first)
    assert tc is not None and tc > t_ap


def test_landing_error_recorded_and_shrinks(scene):
    _, _, res = scene
    cp = res.causal_prediction
    assert cp["samples"] > 0 and cp["bins"]
    first, last = cp["bins"][0], cp["bins"][-1]
    assert last["median_abs_time_error_s"] <= first["median_abs_time_error_s"] + 1e-3


@pytest.mark.parametrize("mode", ["causal", "past", "full"])
def test_arc_modes_draw(scene, mode):
    _, fd, res = scene
    cfg = PipelineConfig()
    cfg.overlay.arc_mode = mode
    r = OverlayRenderer(fd, res, cfg)
    for f in range(0, fd.num_frames, 7):
        img = np.zeros((fd.height, fd.width, 3), np.uint8)
        r.draw(img, f)
    assert img.any()


def test_unknown_arc_mode_rejected(scene):
    _, fd, res = scene
    cfg = PipelineConfig()
    cfg.overlay.arc_mode = "psychic"
    with pytest.raises(ValueError):
        OverlayRenderer(fd, res, cfg)
