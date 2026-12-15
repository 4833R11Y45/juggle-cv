"""Synthetic juggling tracks with known ground truth.

A juggle is a list of contacts (time, x, y). Between consecutive contacts the
ball follows the exact ballistic path through both contact points, with
gravity ``g_rel * 9.81 m/s^2`` expressed in pixels through the ball scale
(``g_rel = 1/k^2`` simulates slow-motion footage conformed by a factor k).
The path is then sampled at arbitrary frame timestamps, with Gaussian
position noise, dropped detections and gross outliers.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from juggle_cv.physics import G, Track

BALL_D_M = 0.2196


@dataclass
class Truth:
    contact_t: np.ndarray
    contact_xy: np.ndarray
    apex_heights_m: np.ndarray  # apex above the launching contact, metres
    px_per_m: float
    g_rel: float


def make_juggle(
    n_touches: int = 6,
    d_px: float = 80.0,
    g_rel: float = 1.0,
    t_first: float = 0.37,
    heights_m: tuple[float, float] = (0.35, 0.9),
    seed: int = 0,
) -> tuple[Truth, callable]:
    rng = np.random.default_rng(seed)
    ppm = d_px / BALL_D_M
    a = 0.5 * g_rel * G * ppm  # px / s^2 coefficient (y down)
    ts, xs, ys, hs = [t_first], [500.0], [900.0], []
    for _ in range(n_touches - 1):
        h_m = rng.uniform(*heights_m)
        y0 = ys[-1]
        y1 = 900.0 + rng.uniform(-40, 40)
        h_px = h_m * ppm
        # Rise time to apex and fall time from apex to the next contact.
        t_up = np.sqrt(h_px / a)
        t_dn = np.sqrt((h_px + (y1 - y0)) / a)
        ts.append(ts[-1] + t_up + t_dn)
        xs.append(xs[-1] + rng.uniform(-60, 60))
        ys.append(y1)
        hs.append(h_m)
    ct = np.array(ts)
    cxy = np.stack([xs, ys], 1)

    def pos(t: np.ndarray) -> np.ndarray:
        t = np.asarray(t, float)
        out = np.full((len(t), 2), np.nan)
        for k in range(len(ct) - 1):
            T = ct[k + 1] - ct[k]
            m = (t >= ct[k]) & (t < ct[k + 1])
            tau = t[m] - ct[k]
            vy = (cxy[k + 1, 1] - cxy[k, 1] - a * T * T) / T
            vx = (cxy[k + 1, 0] - cxy[k, 0]) / T
            out[m, 0] = cxy[k, 0] + vx * tau
            out[m, 1] = cxy[k, 1] + vy * tau + a * tau * tau
        return out

    return Truth(ct, cxy, np.array(hs), ppm, g_rel), pos


def frame_times(kind: str | float, duration: float, seed: int = 0) -> np.ndarray:
    """Timestamps for a constant rate (fps as float) or 'vfr' (random 20-45 fps)."""
    if kind == "vfr":
        rng = np.random.default_rng(seed + 100)
        dts = rng.uniform(1 / 45, 1 / 20, int(duration * 50) + 10)
        t = np.concatenate([[0.0], np.cumsum(dts)])
        return t[t <= duration]
    fps = float(kind)
    return np.arange(0, duration, 1.0 / fps)


def sample_track(
    pos,
    times: np.ndarray,
    d_px: float,
    noise_rel: float = 0.02,
    drop: float = 0.1,
    outliers: int = 2,
    seed: int = 0,
) -> Track:
    rng = np.random.default_rng(seed + 7)
    p = pos(times)
    ok = ~np.isnan(p[:, 0])
    keep = ok & (rng.random(len(times)) >= drop)
    idx = np.nonzero(keep)[0]
    xy = p[idx] + rng.normal(0, noise_rel * d_px, (len(idx), 2))
    d = d_px * (1 + rng.normal(0, 0.02, len(idx)))
    if outliers and len(idx) > 10:
        for j in rng.choice(np.arange(5, len(idx) - 5), outliers, replace=False):
            xy[j] += rng.choice([-1, 1], 2) * 3 * d_px
    return Track(times[idx], xy[:, 0], xy[:, 1], d, idx)


def make_frame_data(times: np.ndarray, pos, d_px: float, width: int = 1920, height: int = 1080, seed: int = 0):
    """A FrameData with ball detections from ``pos`` (small noise), no person
    and a static camera, for analysis-level tests without video or models."""
    from juggle_cv.inference import N_KP, FrameData

    rng = np.random.default_rng(seed + 11)
    n = len(times)
    p = pos(times)
    ball = np.full((n, 5), np.nan)
    ok = ~np.isnan(p[:, 0])
    ball[ok, 0:2] = p[ok] + rng.normal(0, 0.01 * d_px, (int(ok.sum()), 2))
    ball[ok, 2:4] = d_px
    ball[ok, 4] = 0.9
    return FrameData(
        video="synthetic", width=width, height=height, nominal_fps=float(1 / np.median(np.diff(times))),
        time_base_num=1, time_base_den=90000, t=np.asarray(times, float), pts=np.round(times * 90000).astype(int),
        duplicate=np.zeros(n, bool), ball=ball, ball_source=np.where(ok, 0, -1), raw_ball_any=ok,
        n_persons=np.zeros(n, int), n_balls_confident=ok.astype(int), cand=np.zeros((0, 7)),
        persons=np.full((n, 1, 5), np.nan), kpts=np.full((n, 1, N_KP, 3), np.nan),
        cam=np.repeat(np.eye(3)[None], n, 0), cam_inliers=np.full(n, 100),
    )  # fmt: skip
