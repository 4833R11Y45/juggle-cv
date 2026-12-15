"""Online ball tracker: constant-acceleration Kalman filter with gating.

The filter runs in image pixels on the real frame timestamps, so dt varies
naturally with the frame rate. It is only used for association and to decide
where to run the region-of-interest detector; the physics stage re-fits the
raw measurements and never uses filtered positions as detections.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .config import TrackingConfig


def ball_circle(
    cx: float, cy: float, w: float, h: float, frame_w: int, frame_h: int, border_frac: float
) -> tuple[float, float, float] | None:
    """Ball centre and diameter from a detector box, aware of blur and borders.

    Motion blur stretches the box along the direction of travel, so the
    smaller side is the better diameter. A ball cut by the image border gives
    a truncated box instead: the side along the border is then the diameter,
    and the centre is placed one radius in from the box edge that is inside
    the image. A box cut on both axes gives no usable size and returns None.
    ``border_frac`` is how close (as a fraction of the box size) an edge must
    be to the image border to count as cut.
    """
    x0, x1, y0, y1 = cx - w / 2, cx + w / 2, cy - h / 2, cy + h / 2
    tol = border_frac * max(w, h)
    cut_l, cut_r = x0 <= tol, x1 >= frame_w - tol
    cut_t, cut_b = y0 <= tol, y1 >= frame_h - tol
    cut_x, cut_y = cut_l or cut_r, cut_t or cut_b
    if cut_x and cut_y:
        return None
    if cut_x:
        d = h
        if not (cut_l and cut_r):
            cx = x1 - d / 2 if cut_l else x0 + d / 2
    elif cut_y:
        d = w
        if not (cut_t and cut_b):
            cy = y1 - d / 2 if cut_t else y0 + d / 2
    else:
        d = min(w, h)
    return float(cx), float(cy), float(d)


@dataclass
class BallCandidate:
    cx: float
    cy: float
    w: float
    h: float
    score: float
    source: int  # 0 = full-frame pass, 1 = ROI pass

    @property
    def diameter(self) -> float:
        return float(min(self.w, self.h))


class ConstantAccelerationKF:
    """Independent x/y constant-acceleration filters, state [p, v, a]."""

    def __init__(self, xy: np.ndarray, t: float, accel_std: float, meas_std: float) -> None:
        self.x = np.zeros((2, 3))
        self.x[:, 0] = xy
        # Diffuse prior on velocity/acceleration: ~1000 measurement-noise units.
        self.P = np.tile(np.diag([meas_std**2, (1e3 * meas_std) ** 2, (1e4 * meas_std) ** 2]), (2, 1, 1))
        self.t = t
        self.q = accel_std
        self.r = meas_std**2

    def _F(self, dt: float) -> np.ndarray:
        return np.array([[1, dt, 0.5 * dt * dt], [0, 1, dt], [0, 0, 1]])

    def _Q(self, dt: float) -> np.ndarray:
        # Continuous white-jerk model.
        q = self.q**2
        return q * np.array(
            [
                [dt**5 / 20, dt**4 / 8, dt**3 / 6],
                [dt**4 / 8, dt**3 / 3, dt**2 / 2],
                [dt**3 / 6, dt**2 / 2, dt],
            ]
        )

    def predict_state(self, t: float) -> tuple[np.ndarray, np.ndarray]:
        dt = max(t - self.t, 0.0)
        F, Q = self._F(dt), self._Q(dt)
        x = np.einsum("ij,aj->ai", F, self.x)
        P = np.einsum("ij,ajk,lk->ail", F, self.P, F) + Q
        return x, P

    def predict(self, t: float) -> np.ndarray:
        return self.predict_state(t)[0][:, 0]

    def update(self, t: float, xy: np.ndarray, meas_std: float | None = None) -> None:
        x, P = self.predict_state(t)
        r = self.r if meas_std is None else meas_std**2
        for a in range(2):
            S = P[a, 0, 0] + r
            K = P[a, :, 0] / S
            x[a] = x[a] + K * (xy[a] - x[a, 0])
            P[a] = P[a] - np.outer(K, P[a, 0, :])
        self.x, self.P, self.t = x, P, t

    def coast(self, t: float) -> None:
        self.x, self.P = self.predict_state(t)
        self.t = t


class BallTracker:
    def __init__(self, cfg: TrackingConfig, frame_wh: tuple[int, int] | None = None, border_frac: float = 0.0) -> None:
        self.cfg = cfg
        # With the frame size, candidates cut by the image border are measured
        # with ball_circle (side along the border, centre moved inwards), so a
        # half-visible ball is not gated out for looking too small.
        self.frame_wh = frame_wh
        self.border_frac = border_frac
        self.kf: ConstantAccelerationKF | None = None
        self.diameter: float = 0.0
        self.missed = 0
        self.t_last = 0.0  # time of the last accepted measurement

    @property
    def active(self) -> bool:
        return self.kf is not None

    def prediction(self, t: float) -> tuple[np.ndarray, float] | None:
        if self.kf is None:
            return None
        return self.kf.predict(t), self.diameter

    def gate_radius(self, t: float) -> float:
        dt = max(t - self.t_last, 0.0)
        return self.diameter * (self.cfg.gate_base_diameters + self.cfg.gate_velocity_diameters_per_s * dt)

    def circle(self, c: BallCandidate) -> tuple[float, float, float]:
        """Centre and diameter of a candidate (border-aware when the frame size is known)."""
        if self.frame_wh is not None:
            circ = ball_circle(c.cx, c.cy, c.w, c.h, self.frame_wh[0], self.frame_wh[1], self.border_frac)
            if circ is not None:
                return circ
        return c.cx, c.cy, c.diameter

    def score_candidate(self, t: float, c: BallCandidate) -> float | None:
        """Return an association cost (lower is better) or None if gated out."""
        if self.kf is None:
            return None
        pred = self.kf.predict(t)
        cx, cy, cd = self.circle(c)
        d = float(np.hypot(cx - pred[0], cy - pred[1]))
        if d > self.gate_radius(t):
            return None
        ratio = max(cd, 1e-3) / max(self.diameter, 1e-3)
        if ratio > self.cfg.max_size_ratio or ratio < 1 / self.cfg.max_size_ratio:
            return None
        return d / max(self.diameter, 1.0) - 1.5 * c.score

    def start(self, t: float, c: BallCandidate) -> None:
        cx, cy, cd = self.circle(c)
        meas = self.cfg.measurement_noise_diameters * cd
        jerk = self.cfg.process_noise_diameters * cd
        self.kf = ConstantAccelerationKF(np.array([cx, cy]), t, jerk, meas)
        self.diameter = cd
        self.missed = 0
        self.t_last = t

    def update(self, t: float, c: BallCandidate | None) -> None:
        if self.kf is None:
            if c is not None:
                self.start(t, c)
            return
        if c is None:
            self.missed += 1
            self.kf.coast(t)
            if t - self.t_last > self.cfg.max_missed_s:
                self.kf = None
            return
        cx, cy, cd = self.circle(c)
        self.kf.update(t, np.array([cx, cy]), self.cfg.measurement_noise_diameters * cd)
        self.diameter = 0.7 * self.diameter + 0.3 * cd
        self.missed = 0
        self.t_last = t
