"""Status guards on synthetic data: ball not tracked, several players or
balls, small ball, slow-motion evidence."""

from __future__ import annotations

import numpy as np

from juggle_cv.analysis import analyse
from juggle_cv.balls import default_ball
from juggle_cv.config import PipelineConfig, ScopeConfig
from juggle_cv.scope import REASON_UNTRACKED, crowd_flags, find_crowd, find_untracked
from tests.synthetic import frame_times, make_frame_data, make_juggle

SC = ScopeConfig()
FPS = 24.0


def test_untracked_stretch_as_long_as_a_flight_is_low_confidence():
    t = np.arange(96) / FPS
    tracked = np.ones(96, bool)
    tracked[20:26] = False  # 6 frames: shorter than a flight's 8 samples
    tracked[50:60] = False  # 10 frames: a whole flight could hide here
    rr = find_untracked(t, tracked, 1 / FPS, 8)
    assert [(r.frame_start, r.frame_end) for r in rr] == [(50, 59)]
    assert rr[0].kind == "low_confidence" and rr[0].reason == REASON_UNTRACKED


def _res(fd):
    return analyse(fd, default_ball(), PipelineConfig())


def test_mostly_untracked_ball_is_not_ok():
    truth, pos = make_juggle(n_touches=7, d_px=60.0, seed=0)
    times = frame_times(FPS, truth.contact_t[-1] + 0.6)
    fd = make_frame_data(times, pos, 60.0)
    full = _res(fd)
    fd.ball[len(times) // 3 :] = np.nan  # the ball is lost for two thirds of the clip
    res = _res(fd)
    rng = [r for r in res.scope["ranges"] if r["reason"] == REASON_UNTRACKED]
    assert rng and rng[0]["frame_start"] <= len(times) // 3 + 1
    assert res.status != "ok"
    assert res.total_touches < full.total_touches


def _persons(n, second=None):
    p = np.full((n, 2, 5), np.nan)
    p[:, 0] = [800, 200, 1100, 1000, 0.9]
    if second is not None:
        p[:, 1] = second
    return p


def test_second_person_near_the_ball_and_moving_second_ball():
    n = 72
    t = np.arange(n) / FPS
    ball = np.tile([950.0, 600.0, 40.0, 40.0, 0.9], (n, 1))
    # A bystander of similar size right next to the ball: crowded.
    near, _ = crowd_flags(ball, _persons(n, [1000, 220, 1300, 1000, 0.8]), np.zeros((0, 7)), t, SC, 0.3)
    assert near.all()
    # Far away, or small (in the background): not crowded.
    far, _ = crowd_flags(ball, _persons(n, [1700, 220, 1900, 1000, 0.8]), np.zeros((0, 7)), t, SC, 0.3)
    small, _ = crowd_flags(ball, _persons(n, [1000, 500, 1060, 640, 0.8]), np.zeros((0, 7)), t, SC, 0.3)
    assert not far.any() and not small.any()
    # A second ball moving 8 diameters/s is in play; one lying still is not.
    moving = np.array([[f, 300 + 8 * 40 * t[f], 900, 40, 40, 0.8, 0] for f in range(n)])
    still = np.array([[f, 300, 900, 40, 40, 0.8, 0] for f in range(n)])
    _, mv = crowd_flags(ball, _persons(n), moving, t, SC, 0.3)
    _, st = crowd_flags(ball, _persons(n), still, t, SC, 0.3)
    assert mv[1:].all() and not st.any()
    rr = find_crowd(t, near, mv, SC)
    assert len(rr) == 1 and rr[0].kind == "out_of_scope"


def test_small_ball_warns_and_widens_height_uncertainty():
    truth, pos = make_juggle(n_touches=6, d_px=60.0, seed=1)
    times = frame_times(FPS, truth.contact_t[-1] + 0.6)
    big = _res(make_frame_data(times, pos, 60.0))
    truth, pos_s = make_juggle(n_touches=6, d_px=10.0, seed=1)
    small = _res(make_frame_data(times, pos_s, 10.0))
    assert any("small for the detector" in w for w in small.warnings)
    assert not any("small for the detector" in w for w in big.warnings)
    assert small.scale["scale_rel_uncertainty"] > big.scale["scale_rel_uncertainty"] + 0.05


def test_detector_bias_is_a_stated_uncertainty_not_a_correction():
    truth, pos = make_juggle(n_touches=6, d_px=60.0, seed=2)
    times = frame_times(FPS, truth.contact_t[-1] + 0.6)
    fd = make_frame_data(times, pos, 60.0)
    a = analyse(fd, default_ball(), PipelineConfig())
    cfg = PipelineConfig()
    cfg.models.diameter_bias_rel = 0.029
    b = analyse(fd, default_ball(), cfg)
    fa = [f for f in a.flights if f.apex_height_m is not None]
    fb = [f for f in b.flights if f.apex_height_m is not None]
    assert [f.apex_height_m for f in fa] == [f.apex_height_m for f in fb]  # no correction
    assert all(y.apex_height_sigma_m >= x.apex_height_sigma_m for x, y in zip(fa, fb, strict=True))
    assert b.scale["scale_rel_uncertainty"] > a.scale["scale_rel_uncertainty"]


def test_slow_motion_needs_enough_arcs():
    # Apparent gravity 0.5 g (slow motion by 1.4): flagged with many arcs,
    # undetermined with too few to show consistency.
    truth, pos = make_juggle(n_touches=8, d_px=60.0, g_rel=0.5, seed=3)
    times = frame_times(FPS, truth.contact_t[-1] + 0.6)
    many = _res(make_frame_data(times, pos, 60.0))
    assert many.scale["playback_speed"] == "slow_motion"
    truth, pos = make_juggle(n_touches=3, d_px=60.0, g_rel=0.5, seed=3)
    times = frame_times(FPS, truth.contact_t[-1] + 0.6)
    few = _res(make_frame_data(times, pos, 60.0))
    assert few.scale["arcs_in_gravity_estimate"] < 4
    assert few.scale["playback_speed"] == "undetermined"
