"""Body-part attribution geometry on a synthetic skeleton (image y down)."""

from __future__ import annotations

import numpy as np
import pytest

from juggle_cv.attribution import attribute, ground_level, interpolate_keypoints, part_gaps, side_check
from juggle_cv.config import AttributionConfig
from juggle_cv.models.rtmpose import KP

R = 20.0  # ball radius in px
HW = (1000, 800)


def skeleton() -> np.ndarray:
    """A person facing the camera: their right side is on the image left."""
    pts = {
        "head": (400, 100), "nose": (400, 150), "left_eye": (410, 140), "right_eye": (390, 140),
        "left_ear": (425, 145), "right_ear": (375, 145), "neck": (400, 200),
        "left_shoulder": (450, 210), "right_shoulder": (350, 210), "left_elbow": (470, 300),
        "right_elbow": (330, 300), "left_wrist": (480, 380), "right_wrist": (320, 380),
        "left_hip": (430, 450), "right_hip": (370, 450), "hip": (400, 450),
        "left_knee": (440, 650), "right_knee": (360, 650), "left_ankle": (445, 850),
        "right_ankle": (355, 850), "left_heel": (440, 870), "right_heel": (360, 870),
        "left_big_toe": (475, 875), "right_big_toe": (325, 875), "left_small_toe": (465, 878),
        "right_small_toe": (335, 878),
    }  # fmt: skip
    kp = np.zeros((26, 3), np.float32)
    for n, (x, y) in pts.items():
        kp[KP[n]] = (x, y, 0.9)
    return kp


CFG = AttributionConfig()
UP = np.array([0.0, -100.0])
DOWN = np.array([0.0, 100.0])


@pytest.mark.parametrize(
    "ball,label",
    [
        ((325, 875 - R - 4), "right_foot"),  # on top of the right toes
        ((475, 875 - R - 4), "left_foot"),
        ((440 + 0, 540), "left_thigh"),  # in front of the left thigh
        ((360, 540), "right_thigh"),
        ((400, 100 - R - 2), "head"),  # on top of the head
        ((400, 260), "chest"),
    ],
)
def test_labels(ball, label):
    att = attribute(np.array(ball, float), R, [skeleton()], 880.0, DOWN, UP, CFG, HW)
    assert att.label == label, (att.label, att.runner_up)
    assert att.confidence > 0.3


def test_far_from_everything_is_unknown():
    att = attribute(np.array([700.0, 300.0]), R, [skeleton()], 880.0, DOWN, UP, CFG, HW)
    assert att.label == "unknown"


def test_missing_keypoints_do_not_give_confident_wrong_label():
    """Feet not visible: a ball at foot height must not be called a thigh."""
    kp = skeleton()
    for n in ("ankle", "heel", "big_toe", "small_toe"):
        for s in ("left", "right"):
            kp[KP[f"{s}_{n}"], 2] = 0.05
    att = attribute(np.array([325.0, 850.0]), R, [kp], None, DOWN, UP, CFG, HW)
    assert att.label in ("unknown", "right_shin") or att.confidence < 0.3


def test_contact_outside_frame_is_unknown():
    att = attribute(np.array([400.0, 1100.0]), R, [skeleton()], 880.0, DOWN, UP, CFG, HW)
    assert att.label == "unknown"


def test_ground_bounce_vs_launch():
    ball = np.array([600.0, 880.0 - R])  # resting at ground level, away from the feet
    bounce = attribute(ball, R, [skeleton()], 880.0, DOWN, UP, CFG, HW)
    assert bounce.label == "ground"
    launch = attribute(ball, R, [skeleton()], 880.0, None, UP, CFG, HW, allow_ground=False)
    assert launch.label != "ground"


def test_ball_far_below_feet_is_not_ground():
    """Nearer the camera than the player: below the feet in the image."""
    ball = np.array([600.0, 880.0 + 4 * R])
    att = attribute(ball, R, [skeleton()], 880.0, DOWN, UP, CFG, HW)
    assert att.label != "ground"


def test_nearest_person_is_used():
    other = skeleton().copy()
    other[:, 0] += 300  # a second person to the right
    ball = np.array([475.0 + 300, 875 - R - 4])  # on the second person's left foot
    att = attribute(ball, R, [skeleton(), other], 880.0, DOWN, UP, CFG, HW)
    assert att.label == "left_foot" and att.person_index == 1


def test_scale_invariance():
    """Scaling the whole scene (keypoints and ball) does not change the label."""
    for s in (0.25, 1.0, 4.0):
        kp = skeleton()
        kp[:, :2] *= s
        att = attribute(np.array([325.0, 875 - R - 4]) * s, R * s, [kp], 880.0 * s, DOWN, UP, CFG,
                        (int(HW[0] * s), int(HW[1] * s)))  # fmt: skip
        assert att.label == "right_foot"


def test_part_gaps_lower_shin_counts_as_foot():
    kp = skeleton()
    # Ball touching the leg just above the right ankle.
    g = part_gaps(kp, np.array([355.0 - R - 2, 820.0]), R, CFG)
    assert g["right_foot"][0] <= g["right_shin"][0]


def test_keypoint_interpolation_at_sub_frame_time():
    t = np.array([0.0, 0.04])
    k = np.zeros((2, 1, 26, 3), np.float32)
    k[0, 0, :, :2] = 100
    k[1, 0, :, :2] = 200
    k[:, 0, :, 2] = 0.9
    mid = interpolate_keypoints(t, k, 0.01)
    assert mid[0, 0] == pytest.approx(125.0)


def test_ground_level_from_feet():
    t = np.linspace(0, 1, 11)
    k = np.full((11, 1, 26, 3), np.nan, np.float32)
    k[:, 0] = skeleton()
    assert ground_level(k, t, 0.5, 0.3, 0.35) == pytest.approx(878.0)


def test_low_confidence_keypoints_are_not_used():
    """A foot whose keypoints score below the threshold cannot win, and the
    reported keypoint score of a label is never below the threshold."""
    kp = skeleton()
    ball = np.array([475.0, 875.0 - R - 2])  # on the left toes
    good = attribute(ball, R, [kp], None, DOWN, UP, CFG, HW, allow_ground=False)
    assert good.label == "left_foot"
    assert good.keypoint_score >= CFG.keypoint_min_score
    weak = kp.copy()
    for n in ("left_ankle", "left_heel", "left_big_toe", "left_small_toe"):
        weak[KP[n], 2] = CFG.keypoint_min_score * 0.5
    res = attribute(ball, R, [weak], None, DOWN, UP, CFG, HW, allow_ground=False)
    assert res.label != "left_foot"
    if res.label not in ("unknown", "ground"):
        assert res.keypoint_score >= CFG.keypoint_min_score


def _move(kp: np.ndarray, name: str, x: float) -> np.ndarray:
    kp = kp.copy()
    kp[KP[name], 0] = x
    return kp


def test_side_supported_for_frontal_separated_legs():
    assert side_check(skeleton(), "right_foot", R, CFG).supported


def test_side_unsupported_when_legs_cross():
    # Left ankle drawn on the image left of the right ankle while the hips are
    # not swapped: the pose model has probably swapped the legs.
    kp = _move(_move(skeleton(), "left_ankle", 300), "right_ankle", 460)
    chk = side_check(kp, "left_foot", R, CFG)
    assert not chk.supported and "crossed" in chk.reason


def test_side_unsupported_when_legs_overlap():
    kp = _move(_move(skeleton(), "left_ankle", 402), "right_ankle", 398)
    chk = side_check(kp, "right_foot", R, CFG)
    assert not chk.supported and "overlap" in chk.reason


def test_side_unsupported_when_side_on():
    kp = _move(_move(skeleton(), "left_hip", 402), "right_hip", 398)
    chk = side_check(kp, "left_thigh", R, CFG)
    assert not chk.supported and "side-on" in chk.reason


def test_side_check_ignores_non_limb_labels():
    kp = _move(_move(skeleton(), "left_hip", 402), "right_hip", 398)
    assert side_check(kp, "head", R, CFG).supported


def test_planted_foot_loses_to_moving_foot():
    # Ball between both feet, slightly nearer the right (planted) foot; the
    # left ankle moves fast, the right one is still and lower.
    kp = skeleton()
    ball = (398, 850 - R - 6)
    motion = {"left": (8.0, 850.0), "right": (0.2, 870.0)}
    att = attribute(np.array(ball, float), R, [kp], None, DOWN, UP, CFG, HW, ankle_motion=[motion])
    still = attribute(np.array(ball, float), R, [kp], None, DOWN, UP, CFG, HW)
    assert still.label == "right_foot"
    assert att.label == "left_foot"
