"""Person-box propagation: box from keypoints and re-detect triggers (synthetic)."""

import numpy as np

from juggle_cv.config import PersonConfig, PipelineConfig, load_config
from juggle_cv.person_track import PersonPropagator, keypoint_box

WH = (1920, 1080)


def person_kp(cx=960.0, top=200.0, height=700.0, score=0.9, n=26):
    """26 keypoints spread over a standing body of the given height."""
    rng = np.random.default_rng(0)
    kp = np.zeros((n, 3), np.float32)
    kp[:, 0] = cx + rng.uniform(-0.2, 0.2, n) * height
    kp[:, 1] = top + np.linspace(0, height, n)
    kp[:, 2] = score
    return kp


def slots(kp):
    return kp[None]


def test_keypoint_box_padding_and_clipping():
    pc = PersonConfig(box_pad_frac=0.1)
    kp = person_kp()
    box, inside = keypoint_box(kp, WH, pc)
    pad = 0.1 * 700
    assert np.isclose(box[1], 200 - pad) and np.isclose(box[3], 900 + pad)
    assert inside == 1.0
    kp[:, 0] -= 1100  # mostly left of the frame
    box, inside = keypoint_box(kp, WH, pc)
    assert box[0] == 0 and inside < 0.5
    kp[:, 2] = 0.1  # nothing confident
    assert keypoint_box(kp, WH, pc) == (None, 0.0)


def test_redetect_at_start_and_interval_only():
    pc = PersonConfig(propagate=True, redetect_interval_s=1.0)
    p = PersonPropagator(pc, WH)
    fps = 25.0
    calls = []
    box = np.array([[800, 130, 1120, 970.0]])
    for i in range(60):
        t = i / fps
        if p.due(t):
            calls.append(i)
            p.detected(t)
        kp = person_kp()
        p.update(slots(kp), box if p.boxes is None else p.boxes, np.array([0.9]))
    assert calls == [0, 25, 50]


def test_pose_collapse_and_reacquisition():
    pc = PersonConfig(propagate=True)
    p = PersonPropagator(pc, WH)
    assert p.due(0.0)
    p.detected(0.0)
    p.update(slots(person_kp()), np.array([[800, 130, 1120, 970.0]]), np.array([0.9]))
    assert not p.due(0.04)
    bad = person_kp(score=0.1)
    assert not p.pose_ok(bad) and p.reason == "pose collapsed"
    # The player leaves: no keypoints, so the next frame must detect again,
    # and keeps detecting until someone is found.
    p.update(slots(bad), p.boxes, np.array([0.9]))
    assert p.boxes is None and p.due(0.08) and p.due(0.12)
    p.detected(0.12)
    p.update(slots(person_kp()), np.array([[800, 130, 1120, 970.0]]), np.array([0.9]))
    assert not p.due(0.16)


def test_size_jump_and_leaving_frame_trigger_redetect():
    pc = PersonConfig(propagate=True, max_size_change=0.4)
    p = PersonPropagator(pc, WH)
    p.detected(0.0)
    p.update(slots(person_kp(height=700)), np.array([[800, 130, 1120, 970.0]]), np.array([0.9]))
    assert p.boxes is not None
    p.update(slots(person_kp(height=200)), p.boxes, np.array([0.9]))  # keypoints shrink to a third
    assert p.boxes is None and p.reason == "size jump"
    p.detected(0.1)
    p.update(slots(person_kp(cx=-250)), np.array([[0, 130, 100, 970.0]]), np.array([0.9]))
    assert p.boxes is None and p.reason == "left the frame"


def test_second_slot_dropped_alone():
    pc = PersonConfig(propagate=True)
    p = PersonPropagator(pc, WH)
    kp = np.stack([person_kp(), person_kp(score=0.05)])
    boxes = np.array([[800, 130, 1120, 970.0], [100, 130, 400, 970.0]])
    p.update(kp, boxes, np.array([0.9, 0.8]))
    assert np.isfinite(p.boxes[0, 0]) and np.isnan(p.boxes[1, 0])


def test_propagation_off_keeps_cache_key_and_profiles():
    from juggle_cv.cache import _models_key

    cfg = PipelineConfig()
    assert not cfg.person.propagate and cfg.models.person_detector == ""
    assert "person_detector" not in _models_key(cfg)
    split = load_config(profile="mobile_split")
    assert split.person.propagate and split.models.person_detector
    key = _models_key(split)
    assert key["person_detector"] == split.models.person_detector
    assert key["person_detector_classes"] == {"ball": 32, "person": 0}
    assert key["detector_classes"] == {"ball": 1, "person": 0}
