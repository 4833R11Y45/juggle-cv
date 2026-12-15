"""Scope detection (carry, posture, frame rate), side stability and model
profiles, on synthetic data (no video, models or GPU)."""

from __future__ import annotations

import numpy as np
import pytest

from juggle_cv.analysis import analyse
from juggle_cv.attribution import attribute
from juggle_cv.balls import default_ball
from juggle_cv.cache import _models_key
from juggle_cv.config import PipelineConfig, ScopeConfig, load_config
from juggle_cv.scope import REASON_CARRY, REASON_FAST, find_carries, find_not_standing, range_at, runs
from tests.synthetic import frame_times, make_frame_data, make_juggle
from tests.test_attribution import CFG, DOWN, HW, UP, R, skeleton

SC = ScopeConfig()
FPS = 24.0
BALL_D = 0.22


def _t(seconds: float) -> np.ndarray:
    return np.arange(int(seconds * FPS)) / FPS


def test_runs_bridge_short_holes_and_drop_short_runs():
    t = _t(2.0)
    m = np.zeros(len(t), bool)
    m[5:20] = True
    m[21:30] = True  # one-frame hole: bridged
    m[40:43] = True  # too short
    assert runs(m, t, 0.05, 0.3) == [(5, 29)]


def test_ball_resting_on_the_body_is_a_carry():
    t = _t(2.0)
    speed = np.full(len(t), 8.0)
    gap = np.full(len(t), 3.0)
    part = np.array(["right_foot"] * len(t), dtype=object)
    speed[12:36] = 0.8  # 1 s slow, on the foot
    gap[12:36] = 0.1
    out = find_carries(t, speed, gap, part, 1.0, BALL_D, SC)
    assert len(out) == 1 and out[0].reason == REASON_CARRY
    assert out[0].frame_start == 12 and out[0].frame_end == 35
    assert "foot" in out[0].detail


def test_apex_and_ball_resting_on_the_ground_are_not_carries():
    t = _t(2.0)
    part = np.array(["right_foot"] * len(t), dtype=object)
    # Apex of a juggle next to the body: slow for 3 frames only.
    speed = np.full(len(t), 8.0)
    speed[20:23] = 1.0
    assert find_carries(t, speed, np.zeros(len(t)), part, 1.0, BALL_D, SC) == []
    # Ball lying still, but away from the body.
    assert find_carries(t, np.zeros(len(t)), np.full(len(t), 4.0), part, 1.0, BALL_D, SC) == []


def test_slow_motion_apex_is_not_a_carry():
    # A 2.5x slow-motion apex lasts 2.5 times longer in video time; with k it
    # is judged in real time.
    t = _t(3.0)
    speed = np.full(len(t), 8.0 / 2.5)
    speed[20:28] = 1.0 / 2.5  # 0.33 s video time = 0.13 s real time
    part = np.array(["right_thigh"] * len(t), dtype=object)
    assert find_carries(t, speed, np.zeros(len(t)), part, 2.5, BALL_D, SC) == []


def test_touches_inside_a_carry_are_not_counted_but_its_ends_are():
    t = _t(2.0)
    speed = np.full(len(t), 8.0)
    speed[12:36] = 0.5
    part = np.array(["thigh"] * len(t), dtype=object)
    (c,) = find_carries(t, speed, np.where(speed < 1, 0.0, 3.0), part, 1.0, BALL_D, SC)
    assert range_at([c], c.t_start, SC.carry_boundary_tol_s) is None  # the trap that starts it
    assert range_at([c], c.t_end, SC.carry_boundary_tol_s) is None  # the touch that ends it
    assert range_at([c], 0.5 * (c.t_start + c.t_end), SC.carry_boundary_tol_s) is c


def test_posture_seated_stretch_is_out_of_scope():
    t = _t(6.0)
    leg = np.full(len(t), 1.6)  # standing: ankles 1.6 torso lengths below the hips
    tilt = np.full(len(t), 10.0)
    leg[48:96] = 0.2  # 2 s seated
    out = find_not_standing(t, leg, tilt, SC)
    assert len(out) == 1
    assert abs(out[0].frame_start - 48) <= 12 and abs(out[0].frame_end - 95) <= 12
    # Lying: torso horizontal, ankles not measurable.
    leg2 = np.full(len(t), np.nan)
    tilt2 = np.full(len(t), 85.0)
    assert len(find_not_standing(t, leg2, tilt2, SC)) == 1
    # Nothing measurable: no call.
    assert find_not_standing(t, np.full(len(t), np.nan), np.full(len(t), np.nan), SC) == []
    # Standing throughout.
    assert find_not_standing(t, np.full(len(t), 1.5), np.full(len(t), 20.0), SC) == []


def test_frame_rate_adequate_for_ordinary_juggling():
    truth, pos = make_juggle(n_touches=7, d_px=60.0, seed=0)
    times = frame_times(24.0, truth.contact_t[-1] + 0.6)
    res = analyse(make_frame_data(times, pos, 60.0), default_ball(), PipelineConfig())
    fra = res.frame_rate_adequacy
    assert fra["adequate"] and fra["min_fps_needed"] < 24
    assert not any(r["reason"] == REASON_FAST for r in res.scope["ranges"])


def test_taps_faster_than_the_frame_rate_are_low_confidence():
    # Ball bounced on the foot every 4 frames at 24 fps (0.17 s): fewer
    # samples per flight than a fit needs.
    times = frame_times(24.0, 4.0)
    period = 4 / 24.0

    def pos(t):
        ph = np.mod(t, period) / period
        y = 800.0 - 4 * 60.0 * ph * (1 - ph)  # up 1 diameter and back
        return np.stack([np.full_like(t, 900.0), y], 1)

    res = analyse(make_frame_data(times, pos, 60.0), default_ball(), PipelineConfig())
    fra = res.frame_rate_adequacy
    assert not fra["adequate"]
    assert fra["min_fps_needed"] > 24
    fast = [r for r in res.scope["ranges"] if r["reason"] == REASON_FAST]
    assert fast and res.scope["low_confidence_fraction"] > 0.5
    assert res.status != "ok"
    assert res.total_touches == 0 or all(not t.counted for t in res.touches if t.scope)


def test_side_not_reported_when_the_other_leg_is_as_close():
    kp = skeleton()
    # Ball centred between the two shins: either leg explains it.
    att = attribute(np.array([400.0, 740.0]), R, [kp], None, DOWN, UP, CFG, HW)
    assert att.label.partition("_")[2] in ("foot", "shin", "thigh")
    assert att.side_margin < CFG.side_min_margin_radii
    clear = attribute(np.array([325.0, 875 - R - 4]), R, [kp], 880.0, DOWN, UP, CFG, HW)
    assert clear.label == "right_foot" and clear.side_margin > CFG.side_min_margin_radii


def test_pretrained_profile_equals_the_defaults():
    from dataclasses import asdict

    a = load_config(profile="pretrained")
    assert asdict(a) == asdict(PipelineConfig())
    assert _models_key(a) == _models_key(PipelineConfig())


def test_mobile_profile_and_class_mapping():
    m = load_config(profile="mobile")
    assert m.models.profile == "mobile" and m.models.device == "cpu" and m.models.threads > 0
    assert m.models.detector_classes == {"person": 0, "ball": 1}
    two_class = load_config(profile="mobile")
    two_class.models.detector_classes = {"ball": 0, "person": 1}
    # A different class mapping is a different inference result: new cache key.
    assert _models_key(two_class) != _models_key(m)
    with pytest.raises(KeyError):
        load_config(profile="no_such_profile")
