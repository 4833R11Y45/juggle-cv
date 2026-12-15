"""Flight-level outputs: termination, height uncertainty, orientation check."""

from __future__ import annotations

import numpy as np

from juggle_cv.analysis import analyse
from juggle_cv.balls import BallSpec
from juggle_cv.config import PipelineConfig

from .synthetic import BALL_D_M, frame_times, make_frame_data, make_juggle

BALL = BallSpec("test", BALL_D_M, BALL_D_M * 0.986, BALL_D_M * 1.014, "synthetic")


def _result(rate=60.0, rotate=False, seed=0, flip=False):
    truth, pos = make_juggle(n_touches=7, d_px=60.0, seed=seed)
    times = frame_times(rate, truth.contact_t[-1] + 0.6)
    p = pos
    if rotate:  # picture rotated 90 degrees without metadata: gravity points sideways

        def p(t):
            q = pos(t)
            return np.stack([q[:, 1] + 400.0, 1500.0 - q[:, 0]], 1)

    if flip:  # picture upside down without metadata

        def p(t):
            q = pos(t)
            return np.stack([1920.0 - q[:, 0], 1900.0 - q[:, 1]], 1)

    fd = make_frame_data(times, p, 60.0, width=1920, height=1920)
    return truth, analyse(fd, BALL, PipelineConfig())


def test_flights_between_observed_contacts_are_terminated():
    truth, res = _result()
    term = [f for f in res.flights if f.terminated]
    # The ball is only visible between the first and last contact, so neither
    # of those two contacts is detected and the first and last flights have
    # an open end: 7 contacts give 6 flights, 4 of them terminated.
    assert len(res.flights) == len(truth.contact_t) - 1
    assert len(term) == len(truth.contact_t) - 3
    assert all(f.duration_s is not None for f in term)
    assert all(f.duration_s is None and f.end_reason for f in res.flights if not f.terminated)
    assert res.flight_stats["terminated_flights"] == len(term)


def test_track_ending_mid_flight_is_unterminated():
    _, res = _result()
    last = res.flights[-1]
    assert not last.terminated
    assert "unterminated" in " ".join(last.height_flags)


def test_heights_agree_and_total_sigma_covers_both_methods():
    truth, res = _result()
    for f in res.flights:
        if not f.terminated or f.apex_height_m is None:
            continue
        assert f.heights_agree, f
        gap = abs(f.apex_height_m - f.apex_height_physics_m)
        assert f.apex_height_total_sigma_m >= gap / 2 - 1e-3
        assert f.apex_height_total_sigma_m >= f.apex_height_sigma_m - 1e-3
        k = int(np.argmin(np.abs(truth.contact_t - f.t_start)))
        assert abs(f.apex_height_m - truth.apex_heights_m[k]) <= 3 * f.apex_height_total_sigma_m + 0.01


def test_rotated_picture_is_flagged():
    _, ok = _result()
    assert ok.status != "suspect_orientation"
    _, rot = _result(rotate=True)
    assert rot.status == "suspect_orientation"
    assert any("rotated" in w for w in rot.warnings)


def test_upside_down_picture_is_flagged():
    _, res = _result(flip=True)
    assert res.status == "suspect_orientation"
    assert any("upside down" in w for w in res.warnings)
