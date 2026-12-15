"""Scope: which stretches of a clip the touch counter is built for.

The counter assumes a standing player juggling a ball that flies freely
between short contacts (keepy-uppies). Three things break that assumption,
and each is detected from evidence that does not depend on the touches found:

* **Carry / balance / roll**: the ball stays on the body. In free flight the
  ball is slow only near the apex, for at most 2 v / g seconds (0.13 s below
  3 ball diameters per second at real-time gravity), so a ball that is slower
  than that for much longer, while touching a body part, is supported by the
  body. These stretches become ``out_of_scope: ball carried`` and no touches
  are counted inside them (the contacts that start and end a carry still are).
* **Not standing**: the hips are near the height of the ankles relative to
  the torso length, or the torso is far from vertical. Measured only where
  the ankles are confidently visible inside the frame; elsewhere no call is
  made.
* **Too fast for the frame rate**: the ball's low points (local maxima of
  image y) follow each other faster than a flight with the minimum number of
  samples can last, or the ball moves in a way that neither a free-flight
  arc nor a carry explains. These stretches become ``low_confidence``.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

from .attribution import part_gaps
from .config import AttributionConfig, ScopeConfig
from .models.rtmpose import KP
from .physics import PhysicsResult, Track

G_BALL_DIAMETERS = 9.81  # m/s^2; divided by the ball diameter in metres below

REASON_CARRY = "ball carried"
REASON_POSTURE = "not standing"
REASON_FAST = "touches faster than this frame rate resolves"
REASON_UNEXPLAINED = "ball motion not explained by free flight"
REASON_UNTRACKED = "ball not tracked"
REASON_CROWD = "more than one player or ball"


@dataclass
class ScopeRange:
    kind: str  # out_of_scope | low_confidence
    reason: str
    frame_start: int
    frame_end: int  # inclusive
    t_start: float
    t_end: float
    detail: str = ""


def runs(mask: np.ndarray, t: np.ndarray, max_hole_s: float, min_s: float) -> list[tuple[int, int]]:
    """Maximal runs of True (holes up to max_hole_s bridged) lasting >= min_s."""
    out: list[tuple[int, int]] = []
    idx = np.flatnonzero(mask)
    if len(idx) == 0:
        return out
    step = float(np.median(np.diff(t))) if len(t) > 1 else 0.0
    start = prev = idx[0]
    for i in idx[1:]:
        if t[i] - t[prev] > max_hole_s + step + 1e-9:
            if t[prev] - t[start] >= min_s:
                out.append((int(start), int(prev)))
            start = i
        prev = i
    if t[prev] - t[start] >= min_s:
        out.append((int(start), int(prev)))
    return out


def _range(kind: str, reason: str, a: int, b: int, t: np.ndarray, detail: str = "") -> ScopeRange:
    return ScopeRange(kind, reason, int(a), int(b), round(float(t[a]), 4), round(float(t[b]), 4), detail)


# --------------------------------------------------------------------------- #
# Carry
# --------------------------------------------------------------------------- #
def ball_speed(tr: Track, n_frames: int, max_frame_gap: int = 3) -> np.ndarray:
    """Per-frame stabilised ball speed in ball diameters per video second
    (central difference over neighbouring samples; NaN where unknown)."""
    out = np.full(n_frames, np.nan)
    for i in range(1, len(tr) - 1):
        if tr.frame[i + 1] - tr.frame[i - 1] <= max_frame_gap:
            v = np.hypot(tr.x[i + 1] - tr.x[i - 1], tr.y[i + 1] - tr.y[i - 1]) / (tr.t[i + 1] - tr.t[i - 1])
            out[tr.frame[i]] = v / max(tr.d[i], 1e-6)
    return out


def body_gap(kpts: np.ndarray, circ: np.ndarray, ac: AttributionConfig) -> tuple[np.ndarray, np.ndarray]:
    """Per-frame smallest surface gap (ball radii) between the ball and a body
    part other than the arms, and that part's name ('' if none)."""
    n = len(circ)
    gap = np.full(n, np.nan)
    part = np.array([""] * n, dtype=object)
    for f in range(n):
        if np.isnan(circ[f, 0]):
            continue
        r = circ[f, 2] / 2
        for p in range(kpts.shape[1]):
            kp = kpts[f, p]
            if np.isnan(kp).all():
                continue
            for name, (g, _, _) in part_gaps(kp, circ[f, :2], r, ac).items():
                # A ball held against the arm or in the hands is not juggling
                # either, but a ball falling past the forearm looks the same.
                if name.endswith("arm"):
                    continue
                if np.isnan(gap[f]) or g < gap[f]:
                    gap[f], part[f] = g, name
    return gap, part


def find_carries(
    t: np.ndarray, speed: np.ndarray, gap: np.ndarray, part: np.ndarray, k: float, ball_d_m: float, sc: ScopeConfig
) -> list[ScopeRange]:
    """Stretches where the ball is on the body and slower, for longer, than
    free flight allows. ``k`` converts video time to real time (slow motion).
    A ball carried by a moving body (on the neck while the player walks) can
    be faster than the limit and is then missed."""
    t_real = t / k
    slow = speed * k <= sc.carry_speed_diameters_per_s
    mask = slow & (gap <= sc.carry_gap_radii)
    out = []
    # Longest time a ball in free flight stays below the speed limit.
    t_apex = 2 * sc.carry_speed_diameters_per_s / (G_BALL_DIAMETERS / ball_d_m)
    min_s = max(sc.carry_min_s, sc.carry_apex_factor * t_apex)
    for a, b in runs(mask, t_real, sc.carry_max_hole_s, min_s):
        names = [p.partition("_")[2] or p for p in part[a : b + 1] if p]
        region = max(set(names), key=names.count) if names else "body"
        out.append(_range("out_of_scope", REASON_CARRY, a, b, t, f"ball on the {region}"))
    return out


# --------------------------------------------------------------------------- #
# Posture
# --------------------------------------------------------------------------- #
def _iou(a: np.ndarray, b: np.ndarray) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def player_slots(persons: np.ndarray, min_iou: float = 0.3) -> np.ndarray:
    """Pose slot of the player in each frame. Slot 0 is the person nearest the
    ball in that frame, which can be a bystander when the ball passes in
    front of them; the player is followed by box overlap from frame to frame
    instead, and re-taken from slot 0 when the overlap is lost."""
    n, p = persons.shape[:2]
    out = np.zeros(n, int)
    prev = None
    for f in range(n):
        best, best_iou = 0, 0.0
        if prev is not None:
            for s in range(p):
                if not np.isnan(persons[f, s, 0]):
                    v = _iou(prev, persons[f, s, :4])
                    if v > best_iou:
                        best, best_iou = s, v
            if best_iou < min_iou:
                best = 0
        out[f] = best
        if not np.isnan(persons[f, best, 0]):
            prev = persons[f, best, :4]
    return out


def posture_metrics(
    kpts: np.ndarray, persons: np.ndarray, circ: np.ndarray, wh: tuple[int, int], sc: ScopeConfig, kp_thr: float
) -> tuple[np.ndarray, np.ndarray]:
    """Per frame: (lowest visible ankle y - hip y) / torso length, and the
    torso's angle from vertical in degrees. NaN where not measurable."""
    w, h = wh
    n = len(kpts)
    leg = np.full(n, np.nan)
    tilt = np.full(n, np.nan)
    band = sc.posture_edge_band_frac * min(w, h)
    slots = player_slots(persons)
    for f in range(n):
        slot = int(slots[f])
        kp = kpts[f, slot]
        if np.isnan(kp).all():
            continue

        def ok(name: str, kp: np.ndarray = kp) -> bool:
            return bool(kp[KP[name], 2] >= kp_thr)

        if ok("neck") and ok("hip"):
            top, hip = kp[KP["neck"], :2], kp[KP["hip"], :2]
        elif all(ok(x) for x in ("left_shoulder", "right_shoulder", "left_hip", "right_hip")):
            top = 0.5 * (kp[KP["left_shoulder"], :2] + kp[KP["right_shoulder"], :2])
            hip = 0.5 * (kp[KP["left_hip"], :2] + kp[KP["right_hip"], :2])
        else:
            continue
        v = hip - top
        torso = float(np.hypot(*v))
        if torso < 1.0:
            continue
        tilt[f] = float(np.degrees(np.arctan2(abs(v[0]), v[1])))
        ys = [
            kp[KP[a], 1] for a in ("left_ankle", "right_ankle")
            if kp[KP[a], 2] >= sc.posture_ankle_min_score
            and band <= kp[KP[a], 0] <= w - band and band <= kp[KP[a], 1] <= h - band
        ]  # fmt: skip
        if ys:
            leg[f] = (max(ys) - hip[1]) / torso
    return leg, tilt


def find_not_standing(t: np.ndarray, leg: np.ndarray, tilt: np.ndarray, sc: ScopeConfig) -> list[ScopeRange]:
    down = ((leg < sc.posture_min_leg_ratio) & np.isfinite(leg)) | (tilt > sc.posture_max_tilt_deg)
    up = (leg >= sc.posture_min_leg_ratio) & (tilt <= sc.posture_max_tilt_deg)
    decided = down | up
    n = len(t)
    mask = np.zeros(n, bool)
    standing = np.zeros(n, bool)
    half = sc.posture_window_s / 2
    lo = np.searchsorted(t, t - half)
    hi = np.searchsorted(t, t + half, side="right")
    for f in range(n):
        dsum = int(decided[lo[f] : hi[f]].sum())
        if dsum >= sc.posture_min_decided_frac * (hi[f] - lo[f]) and dsum > 0:
            nd = int(down[lo[f] : hi[f]].sum())
            mask[f] = nd > 0.5 * dsum
            standing[f] = nd < 0.5 * dsum
    found = runs(mask, t, sc.posture_max_hole_s, sc.posture_min_duration_s)
    # Two not-standing stretches separated only by frames without a decision
    # (ankles hidden, torso not visible) are one: nothing shows the player
    # standing up in between.
    merged: list[tuple[int, int]] = []
    for a, b in found:
        if merged and not standing[merged[-1][1] + 1 : a].any():
            merged[-1] = (merged[-1][0], b)
        else:
            merged.append((a, b))
    return [
        _range("out_of_scope", REASON_POSTURE, a, b, t, "hips near ankle height or torso far from vertical")
        for a, b in merged
    ]


# --------------------------------------------------------------------------- #
# Ball not tracked
# --------------------------------------------------------------------------- #
def find_untracked(
    t: np.ndarray, tracked: np.ndarray, frame_dt: float, min_samples_per_flight: int
) -> list[ScopeRange]:
    """Stretches where the ball is not tracked for at least as many frames as
    a flight needs samples: a whole touch-flight-touch could hide there, so
    the count across them is not asserted."""
    min_s = max(min_samples_per_flight - 1, 1) * frame_dt - 1e-6
    return [
        _range("low_confidence", REASON_UNTRACKED, a, b, t, "the ball is not tracked (out of frame or not detected)")
        for a, b in runs(~tracked, t, 0.0, min_s)
    ]


# --------------------------------------------------------------------------- #
# More than one player or ball
# --------------------------------------------------------------------------- #
def _majority_runs(t: np.ndarray, flag: np.ndarray, window_s: float, min_s: float, max_hole_s: float):
    half = window_s / 2
    lo = np.searchsorted(t, t - half)
    hi = np.searchsorted(t, t + half, side="right")
    c = np.concatenate([[0], np.cumsum(flag)])
    mask = (c[hi] - c[lo]) > 0.5 * (hi - lo)
    return runs(mask, t, max_hole_s, min_s)


def crowd_flags(
    ball: np.ndarray, persons: np.ndarray, cand: np.ndarray, t: np.ndarray, sc: ScopeConfig, acquire_score: float
) -> tuple[np.ndarray, np.ndarray]:
    """Per frame: (another person near the ball, another ball moving).

    Another person: the second person box (the pose slots are ordered by
    distance to the ball) is at least ``crowd_person_min_height_frac`` of the
    first one's height and the ball is within ``crowd_person_near_heights``
    of its height from it. Needs two person slots (max_persons_for_pose >= 2).
    Another ball: a confident ball detection at least 2 diameters from the
    tracked ball that moves faster than the carry speed between consecutive
    frames (a ball lying still is not counted)."""
    n = len(t)
    person = np.zeros(n, bool)
    if persons.shape[1] >= 2:
        for f in range(n):
            a, b = persons[f, 0, :4], persons[f, 1, :4]
            if not (np.isfinite(a[0]) and np.isfinite(b[0]) and np.isfinite(ball[f, 0])):
                continue
            ha, hb = a[3] - a[1], b[3] - b[1]
            if hb < sc.crowd_person_min_height_frac * ha:
                continue
            dx = max(b[0] - ball[f, 0], 0, ball[f, 0] - b[2])
            dy = max(b[1] - ball[f, 1], 0, ball[f, 1] - b[3])
            person[f] = np.hypot(dx, dy) <= sc.crowd_person_near_heights * hb
    other: list[np.ndarray] = [np.zeros((0, 3))] * n
    if len(cand):
        conf = cand[cand[:, 5] >= acquire_score]
        for f in np.unique(conf[:, 0]).astype(int):
            if f >= n or not np.isfinite(ball[f, 0]):
                continue
            c = conf[conf[:, 0] == f]
            d = max(float(np.nanmax(ball[f, 2:4])), 1.0)
            far = np.hypot(c[:, 1] - ball[f, 0], c[:, 2] - ball[f, 1]) >= 2 * d
            if far.any():
                other[f] = np.column_stack([c[far, 1], c[far, 2], np.full(far.sum(), d)])
    moving = np.zeros(n, bool)
    for f in range(1, n):
        a, b = other[f - 1], other[f]
        dt = t[f] - t[f - 1]
        if len(a) == 0 or len(b) == 0 or dt <= 0:
            continue
        dist = np.hypot(b[:, None, 0] - a[None, :, 0], b[:, None, 1] - a[None, :, 1]).min(axis=1)
        v = dist / b[:, 2] / dt  # diameters per second
        moving[f] = bool(np.any((v >= sc.carry_speed_diameters_per_s) & (v <= sc.crowd_ball_max_speed_d_per_s)))
    return person, moving


def find_crowd(t: np.ndarray, person: np.ndarray, moving: np.ndarray, sc: ScopeConfig) -> list[ScopeRange]:
    found = _majority_runs(t, person | moving, sc.crowd_window_s, sc.crowd_min_duration_s, sc.posture_max_hole_s)
    return [
        _range("out_of_scope", REASON_CROWD, a, b, t, "another person near the ball or another ball in play")
        for a, b in found
    ]


# --------------------------------------------------------------------------- #
# Frame rate
# --------------------------------------------------------------------------- #
def low_points(tr: Track, prominence_d: float, max_gap_s: float) -> np.ndarray:
    """Track indices of the ball's low points: local maxima of image y that
    stand at least ``prominence_d`` ball diameters above the track on both
    sides (within contiguous pieces of track)."""
    y = tr.y
    n = len(y)
    out = []
    for i in range(1, n - 1):
        if not (y[i] >= y[i - 1] and y[i] > y[i + 1]):
            continue
        ok = True
        for step in (-1, 1):
            j, lo = i, y[i]
            while 0 <= j + step < n and abs(tr.t[j + step] - tr.t[j]) <= max_gap_s:
                j += step
                if y[j] > y[i]:
                    break
                lo = min(lo, y[j])
            if y[i] - lo < prominence_d * tr.d[i]:
                ok = False
                break
        if ok:
            out.append(i)
    return np.asarray(out, int)


def frame_rate_evidence(
    t: np.ndarray, tr: Track, phys: PhysicsResult, carries: list[ScopeRange], frame_dt: float, min_samples: int,
    speed: np.ndarray, sc: ScopeConfig,
) -> tuple[list[ScopeRange], dict]:  # fmt: skip
    """Low-confidence ranges and the frame-rate adequacy summary, from the
    raw track (not from the touches found)."""
    out: list[ScopeRange] = []
    lp = low_points(tr, sc.low_point_prominence_diameters, sc.low_point_max_gap_s)
    iv = np.diff(tr.t[lp]) if len(lp) > 1 else np.array([])
    min_t = min_samples * frame_dt
    for i in np.flatnonzero(iv < min_t):
        a, b = int(tr.frame[lp[i]]), int(tr.frame[lp[i + 1]])
        out.append(_range("low_confidence", REASON_FAST, a, b, t, f"low points {iv[i]:.2f} s apart"))
    # Ball seen and moving, but in no fitted flight or stall and not carried.
    n = len(t)
    seen = np.zeros(n, bool)
    seen[tr.frame] = True
    explained = np.zeros(n, bool)
    for s in phys.segments:
        if s.kind in ("flight", "stall"):
            explained[tr.frame[s.idx[0]] : tr.frame[s.idx[-1]] + 1] = True
    for c in carries:
        explained[c.frame_start : c.frame_end + 1] = True
    moving = np.nan_to_num(speed, nan=np.inf) > sc.carry_speed_diameters_per_s
    for a, b in runs(seen & ~explained & moving, t, sc.unexplained_max_hole_s, sc.unexplained_min_s):
        out.append(_range("low_confidence", REASON_UNEXPLAINED, a, b, t))
    p10 = float(np.percentile(iv, 10)) if len(iv) else None
    need = min_samples / p10 if p10 else None
    fps = 1.0 / frame_dt if frame_dt > 0 else None
    summary = {
        "sampling_interval_s": round(frame_dt, 5),
        "min_samples_per_flight_required": min_samples,
        "ball_low_points": int(len(lp)),
        "low_point_interval_median_s": None if not len(iv) else round(float(np.median(iv)), 4),
        "low_point_interval_p10_s": None if p10 is None else round(p10, 4),
        "min_fps_needed": None if need is None else round(need, 1),
        "fps": None if fps is None else round(fps, 3),
        "adequate": bool(need is None or (fps is not None and fps >= need))
        and not any(r.reason == REASON_FAST for r in out),
        "note": (
            "Evidence from the raw ball track, independent of the touches found: intervals between the "
            "ball's low points (each one a probable contact) and stretches of moving ball that no "
            "free-flight arc explains. min_fps_needed = required samples per flight / 10th percentile "
            "of the low-point intervals. Contacts that leave no trace in the track (a soft brush in "
            "the middle of an arc) cannot be seen here."
        ),
    }
    return out, summary


# --------------------------------------------------------------------------- #
# Combination
# --------------------------------------------------------------------------- #
def coverage(ranges: list[ScopeRange], n: int) -> np.ndarray:
    m = np.zeros(n, bool)
    for r in ranges:
        m[r.frame_start : r.frame_end + 1] = True
    return m


def summary(ranges: list[ScopeRange], t: np.ndarray, sc: ScopeConfig) -> dict:
    n = len(t)
    out_m = coverage([r for r in ranges if r.kind == "out_of_scope"], n)
    low_m = coverage([r for r in ranges if r.kind == "low_confidence"], n) & ~out_m
    return {
        "definition": (
            "In scope: a standing player juggling a ball that flies freely between short contacts. "
            "Touches inside out_of_scope or low_confidence ranges are not counted; see 'uncounted'."
        ),
        "in_scope_fraction": round(float(1 - (out_m | low_m).mean()) if n else 1.0, 4),
        "out_of_scope_fraction": round(float(out_m.mean()) if n else 0.0, 4),
        "low_confidence_fraction": round(float(low_m.mean()) if n else 0.0, 4),
        "ranges": [asdict(r) for r in sorted(ranges, key=lambda r: r.frame_start)],
    }


def range_at(ranges: list[ScopeRange], t: float, boundary_tol_s: float) -> ScopeRange | None:
    """The scope range containing time t. A carry's own start and end
    (within boundary_tol_s) are outside it: the contact that stops the ball
    and the one that sends it off again are real touches."""
    for r in ranges:
        if r.reason == REASON_CARRY:
            if r.t_start + boundary_tol_s < t < r.t_end - boundary_tol_s:
                return r
        elif r.t_start <= t <= r.t_end:
            return r
    return None
