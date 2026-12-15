"""Causal flight prediction and its error against what happened.

At time t during a flight, a causal predictor may only use ball samples of
that flight observed up to t. It fits the same model as the physics stage
(x linear, y quadratic in time) with the clip's apparent-gravity estimate as
a prior. Two inputs are not causal and are stated as such: the gravity scale
is one number estimated from the whole clip, and the flight's first sample
comes from the hindsight segmentation (where the previous contact was).

The prediction is evaluated against the flight's actual end contact: the
predicted time at which the ball reaches the contact's height on the way
down, and the horizontal position there.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .physics import Fit, PhysicsResult, Segment, Track, _fit_idx

MIN_CAUSAL_SAMPLES = 3  # a quadratic needs three points


@dataclass
class CausalFit:
    fit: Fit
    n: int
    t_last: float  # time of the last sample used


def causal_fit(
    tr: Track, seg: Segment, t: float, ball_d_m: float, g_rel: float | None, noise: float
) -> CausalFit | None:
    idx = seg.idx[tr.t[seg.idx] <= t + 1e-9]
    if idx.size < MIN_CAUSAL_SAMPLES:
        return None
    return CausalFit(_fit_idx(tr, idx, noise, ball_d_m, g_rel), int(idx.size), float(tr.t[idx[-1]]))


def crossing_time(fit: Fit, y: float, after: float) -> float | None:
    """First time after ``after`` at which the fitted y reaches ``y`` going down (image y grows)."""
    c2, c1, c0 = fit.cy[2], fit.cy[1], fit.cy[0] - y
    if c2 <= 0:
        return None
    disc = c1 * c1 - 4 * c2 * c0
    if disc < 0:
        return None
    tau = (-c1 + np.sqrt(disc)) / (2 * c2)  # later root: descending branch
    t = fit.t0 + tau
    return float(t) if t >= after else None


def landing_errors(
    phys: PhysicsResult, ball_d_m: float, noise: float, step_s: float, bins_s: tuple[float, ...]
) -> dict:
    """Causal landing-time and landing-position errors versus time since the
    flight's launching contact, over flights with contacts at both ends."""
    tr = phys.track
    start = {c.after: c for c in phys.contacts if c.observed}
    end = {c.before: c for c in phys.contacts if c.observed}
    rows = []
    for si, s in enumerate(phys.segments):
        if s.kind != "flight" or si not in start or si not in end:
            continue
        t0, ce = start[si].t, end[si]
        for t in np.arange(t0 + step_s, ce.t, step_s):
            cf = causal_fit(tr, s, float(t), ball_d_m, phys.g_rel_global, noise)
            if cf is None:
                continue
            tl = crossing_time(cf.fit, ce.y, cf.t_last)
            if tl is None:
                continue
            x_pred = float(cf.fit.pos(tl)[0])
            rows.append((t - t0, (t - t0) / (ce.t - t0), tl - ce.t, abs(x_pred - ce.x) / ce.d_px))
    out = {"samples": len(rows), "bins": []}
    if not rows:
        return out
    a = np.array(rows)
    edges = (0.0, *bins_s, np.inf)
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (a[:, 0] >= lo) & (a[:, 0] < hi)
        if not m.any():
            continue
        out["bins"].append({
            "since_touch_s": [round(lo, 3), None if np.isinf(hi) else round(hi, 3)],
            "n": int(m.sum()),
            "median_abs_time_error_s": round(float(np.median(np.abs(a[m, 2]))), 4),
            "p90_abs_time_error_s": round(float(np.percentile(np.abs(a[m, 2]), 90)), 4),
            "median_position_error_diameters": round(float(np.median(a[m, 3])), 3),
            "p90_position_error_diameters": round(float(np.percentile(a[m, 3], 90)), 3),
        })  # fmt: skip
    out["note"] = (
        "Prediction at time t uses only this flight's samples up to t plus the clip-wide gravity scale; "
        "error = predicted minus actual time at which the ball reaches the next contact's height, and the "
        "horizontal distance there in ball diameters. Video seconds."
    )
    return out
