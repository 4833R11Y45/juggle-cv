"""Person-box propagation: run the person detector only now and then.

After a successful pose, the next frame's person box is the padded bounding
box of the confident keypoints. The detector runs again at the start, every
`redetect_interval_s`, when the pose collapses (too few confident keypoints)
and when the propagated box becomes implausible (its size jumps or it leaves
the frame). Every threshold is relative to the person's own size, so the
logic does not depend on the video resolution.
"""

from __future__ import annotations

import numpy as np

from .config import PersonConfig


def keypoint_box(kp: np.ndarray, wh: tuple[int, int], pc: PersonConfig) -> tuple[np.ndarray | None, float]:
    """Padded box around the confident keypoints, clipped to the frame.

    Returns (box x1 y1 x2 y2, fraction of the unclipped box inside the frame),
    or (None, 0) when fewer than `min_keypoints` keypoints are confident.
    """
    m = np.isfinite(kp[:, 2]) & (kp[:, 2] >= pc.kp_min_score)
    if int(m.sum()) < pc.min_keypoints:
        return None, 0.0
    x0, x1 = float(kp[m, 0].min()), float(kp[m, 0].max())
    y0, y1 = float(kp[m, 1].min()), float(kp[m, 1].max())
    pad = pc.box_pad_frac * max(x1 - x0, y1 - y0, 1.0)
    box = np.array([x0 - pad, y0 - pad, x1 + pad, y1 + pad], np.float64)
    area = (box[2] - box[0]) * (box[3] - box[1])
    w, h = wh
    clipped = np.array([max(box[0], 0), max(box[1], 0), min(box[2], w), min(box[3], h)])
    inside = max(clipped[2] - clipped[0], 0) * max(clipped[3] - clipped[1], 0)
    return clipped, float(inside / area) if area > 0 else 0.0


def _diag(b: np.ndarray) -> float:
    return float(np.hypot(b[2] - b[0], b[3] - b[1]))


class PersonPropagator:
    """Decides, frame by frame, whether the person detector must run."""

    def __init__(self, pc: PersonConfig, wh: tuple[int, int]) -> None:
        self.pc = pc
        self.wh = wh
        self.boxes: np.ndarray | None = None  # (S, 4) boxes for this frame's pose, NaN rows unused
        self.scores: np.ndarray | None = None  # detector score carried with each slot
        self.last_detect_t = -np.inf
        self.reason = "start"  # why the detector ran last (for diagnostics)

    def due(self, t: float) -> bool:
        """True when this frame needs the person detector."""
        if self.boxes is None:
            return True
        if t - self.last_detect_t >= self.pc.redetect_interval_s - 1e-9:
            self.reason = "interval"
            return True
        return False

    def pose_ok(self, kp0: np.ndarray) -> bool:
        """Pose on a propagated box is usable (enough confident keypoints in slot 0)."""
        m = np.isfinite(kp0[:, 2]) & (kp0[:, 2] >= self.pc.kp_min_score)
        if int(m.sum()) < self.pc.min_keypoints:
            self.reason = "pose collapsed"
            return False
        return True

    def detected(self, t: float) -> None:
        self.last_detect_t = t

    def update(self, kp: np.ndarray, boxes: np.ndarray, scores: np.ndarray) -> None:
        """Set next frame's boxes from this frame's keypoints (S, K, 3) and boxes (S, 4)."""
        nxt = np.full((len(boxes), 4), np.nan)
        for s in range(len(boxes)):
            if not np.isfinite(boxes[s, 0]):
                continue
            b, inside = keypoint_box(kp[s], self.wh, self.pc)
            if b is None or inside < self.pc.min_inside_frac:
                if s == 0:
                    self.reason = "too few keypoints" if b is None else "left the frame"
                    self.boxes = None
                    return
                continue
            ratio = _diag(b) / max(_diag(boxes[s]), 1e-6)
            if abs(np.log(ratio)) > np.log1p(self.pc.max_size_change):
                if s == 0:
                    self.reason = "size jump"
                    self.boxes = None
                    return
                continue
            nxt[s] = b
        self.boxes = nxt if np.isfinite(nxt[0, 0]) else None
        self.scores = np.asarray(scores, np.float64).copy()
        if self.boxes is None:
            self.reason = "no player"
