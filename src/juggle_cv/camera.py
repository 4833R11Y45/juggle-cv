"""Global camera-motion estimation.

Several clips are hand-held or tilt to follow the player. A pan adds the camera
motion to the ball's image trajectory and breaks the parabola model, so ball
positions are mapped into the coordinate frame of the first frame
("stabilised" coordinates) before any physics is fitted.

Per frame pair we track Shi-Tomasi corners with pyramidal Lucas-Kanade on a
downscaled grey image, mask out the person and ball boxes (they move on their
own), and fit a similarity transform (rotation, uniform scale, translation)
with RANSAC. Transforms are chained to give ``M_t``: current frame -> frame 0.
"""

from __future__ import annotations

import cv2
import numpy as np

from .config import CameraConfig


def _to3(m: np.ndarray) -> np.ndarray:
    out = np.eye(3)
    out[:2] = m
    return out


class CameraMotionEstimator:
    def __init__(self, cfg: CameraConfig) -> None:
        self.cfg = cfg
        self._prev: np.ndarray | None = None
        self._scale = 1.0
        self._acc = np.eye(3)  # current -> first frame
        self.inliers: list[int] = []

    def _mask(self, shape: tuple[int, int], person_boxes: np.ndarray, ball_boxes: np.ndarray) -> np.ndarray:
        """Exclude the ball (padded) and the people. In close-ups a person box
        can cover most of the frame; then only the ball is masked and RANSAC
        has to reject the player's own motion as outliers."""
        ball_mask = np.full(shape, 255, np.uint8)
        for x1, y1, x2, y2 in np.asarray(ball_boxes).reshape(-1, 4) * self._scale:
            pad = self.cfg.ball_mask_pad * max(x2 - x1, y2 - y1)
            cv2.rectangle(ball_mask, (int(x1 - pad), int(y1 - pad)), (int(x2 + pad), int(y2 + pad)), 0, -1)
        mask = ball_mask.copy()
        for x1, y1, x2, y2 in np.asarray(person_boxes).reshape(-1, 4) * self._scale:
            cv2.rectangle(mask, (int(x1), int(y1)), (int(x2), int(y2)), 0, -1)
        if (mask > 0).mean() < self.cfg.min_background_frac:
            return ball_mask
        return mask

    def update(self, image: np.ndarray, person_boxes: np.ndarray, ball_boxes: np.ndarray) -> np.ndarray:
        """Feed the next frame; return the 3x3 map current-frame -> frame 0."""
        if not self.cfg.enabled:
            self.inliers.append(0)
            return np.eye(3)
        h, w = image.shape[:2]
        self._scale = self.cfg.work_width / max(w, h)
        small = cv2.resize(image, (int(round(w * self._scale)), int(round(h * self._scale))))
        grey = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        if self._prev is None:
            self._prev = grey
            self.inliers.append(0)
            return self._acc.copy()
        mask = self._mask(grey.shape, person_boxes, ball_boxes)
        pts = cv2.goodFeaturesToTrack(
            self._prev,
            maxCorners=self.cfg.max_features,
            qualityLevel=self.cfg.feature_quality,
            minDistance=self.cfg.feature_min_distance_px,
            mask=mask,
        )
        step = np.eye(3)
        n_in = 0
        if pts is not None and len(pts) >= self.cfg.min_inliers:
            nxt, st, _ = cv2.calcOpticalFlowPyrLK(
                self._prev,
                grey,
                pts,
                None,
                winSize=(self.cfg.lk_window_px, self.cfg.lk_window_px),
                maxLevel=self.cfg.lk_pyramid_levels,
            )
            good = st.ravel() == 1
            if good.sum() >= self.cfg.min_inliers:
                # Transform current -> previous.
                m, inl = cv2.estimateAffinePartial2D(
                    nxt[good], pts[good], method=cv2.RANSAC, ransacReprojThreshold=self.cfg.ransac_reproj_px
                )
                if m is not None and inl is not None and inl.sum() >= self.cfg.min_inliers:
                    n_in = int(inl.sum())
                    s = 1.0 / self._scale
                    # Express in full-resolution pixels.
                    m = m.copy()
                    m[:, 2] *= s
                    step = _to3(m)
        self._acc = self._acc @ step
        self._prev = grey
        self.inliers.append(n_in)
        return self._acc.copy()

    def repeat(self) -> np.ndarray:
        """A duplicated frame: no camera motion, state unchanged."""
        self.inliers.append(self.inliers[-1] if self.inliers else 0)
        return self._acc.copy()


def motion_summary(cams: np.ndarray, inliers: np.ndarray, width: int, height: int, cfg: CameraConfig) -> dict:
    """How much the camera moved, relative to the frame, and whether the
    compensation had enough background features to be trusted."""
    diag = float(np.hypot(width, height))
    c = np.array([width / 2, height / 2])
    centres = np.array([apply(m, c)[0] for m in cams])
    shift = np.hypot(*(centres - centres[0]).T) / diag
    scales = np.array([scale_of(m) for m in cams])
    steps = np.hypot(*np.diff(centres, axis=0).T) / diag if len(centres) > 1 else np.zeros(0)
    weak = float(np.mean(inliers[1:] < cfg.min_inliers)) if len(inliers) > 1 else 0.0
    significant = bool(shift.max() > cfg.significant_shift_frac or abs(scales.max() - 1) > cfg.significant_zoom
                       or abs(scales.min() - 1) > cfg.significant_zoom)  # fmt: skip
    return {
        "compensated": cfg.enabled,
        "model": "2D similarity (rotation, uniform scale, translation) from background optical flow",
        "max_cumulative_shift_frac_of_diagonal": round(float(shift.max()), 4),
        "max_step_shift_frac_of_diagonal": round(float(steps.max()) if len(steps) else 0.0, 5),
        "scale_range": [round(float(scales.min()), 4), round(float(scales.max()), 4)],
        "frames_with_weak_estimate_frac": round(weak, 4),
        "significant": significant,
    }


def apply(m: np.ndarray, xy: np.ndarray) -> np.ndarray:
    """Apply a 3x3 affine to (N, 2) points."""
    xy = np.asarray(xy, np.float64).reshape(-1, 2)
    return xy @ m[:2, :2].T + m[:2, 2]


def scale_of(m: np.ndarray) -> float:
    return float(np.sqrt(abs(np.linalg.det(m[:2, :2]))))
