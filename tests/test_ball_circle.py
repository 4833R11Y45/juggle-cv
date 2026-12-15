"""Ball centre and diameter from detector boxes, including border cuts."""

from __future__ import annotations

import pytest

from juggle_cv.tracking import ball_circle

W, H, TOL = 1920, 1080, 0.02


def test_inside_frame_uses_smaller_side():
    # Motion blur stretches the box along the motion: the short side is the ball.
    assert ball_circle(500, 500, 100, 130, W, H, TOL) == (500, 500, 100)


@pytest.mark.parametrize(
    "box,expect",
    [
        # Ball of diameter 100 centred at y=1060: bottom 40 px are outside the image.
        ((500, 1045, 100, 70), (500, 1060, 100)),
        # Centred at y=20: top part outside.
        ((500, 35, 100, 70), (500, 20, 100)),
        # Centred at x=1900: right part outside.
        ((1885, 500, 70, 100), (1900, 500, 100)),
        # Centred at x=10: left part outside.
        ((30, 500, 60, 100), (10, 500, 100)),
    ],
)
def test_border_cut_recovers_centre_and_diameter(box, expect):
    cx, cy, d = ball_circle(*box, W, H, TOL)
    assert d == pytest.approx(expect[2])
    assert cx == pytest.approx(expect[0])
    assert cy == pytest.approx(expect[1])


def test_corner_cut_gives_no_size():
    assert ball_circle(20, 20, 40, 40, W, H, TOL) is None


def test_tracker_accepts_ball_cut_by_bottom_edge():
    from juggle_cv.config import TrackingConfig
    from juggle_cv.tracking import BallCandidate, BallTracker

    tr = BallTracker(TrackingConfig(), frame_wh=(1920, 1080), border_frac=0.02)
    tr.update(0.0, BallCandidate(900, 900, 240, 240, 0.9, 0))
    tr.update(1 / 30, BallCandidate(900, 940, 240, 240, 0.9, 0))
    # Next frame: ball half below the bottom edge, box 240 wide but 100 tall.
    cut = BallCandidate(900, 1030, 240, 100, 0.9, 0)
    assert tr.score_candidate(2 / 30, cut) is not None
    blind = BallTracker(TrackingConfig())
    blind.update(0.0, BallCandidate(900, 900, 240, 240, 0.9, 0))
    blind.update(1 / 30, BallCandidate(900, 940, 240, 240, 0.9, 0))
    assert blind.score_candidate(2 / 30, cut) is None
