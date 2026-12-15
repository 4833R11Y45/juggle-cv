"""Stage 2+3 driver: turn cached per-frame data into touch events and flights."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

import numpy as np

from . import camera
from . import scope as scope_mod
from .attribution import (
    Attribution,
    ankle_motion,
    attribute,
    ground_level,
    interpolate_keypoints,
    side_check,
    side_from_image,
)
from .balls import BallSpec
from .camera import motion_summary
from .config import PipelineConfig
from .inference import FrameData
from .physics import DEFAULT_NOISE_DIAMETERS, G, PhysicsResult, Track, analyse_track
from .prediction import landing_errors
from .tracking import ball_circle


@dataclass
class TouchEvent:
    index: int
    kind: str  # see EVENT_KINDS
    t: float  # video seconds from first frame (sub-frame)
    t_sigma: float
    frame_float: float  # fractional frame position of t, interpolated from PTS
    body_part: str
    confidence: float
    observed: bool
    x_img: float  # ball centre in image pixels at the contact
    y_img: float
    r_img: float
    gap_radii: float
    runner_up: str | None
    notes: str = ""
    keypoint_score: float | None = None  # lowest score of the keypoints behind the label (None: no body part)
    side_note: str = ""  # why the side is not supported
    counted: bool = True  # included in the touch total (a player juggling contact)
    # Estimated contact point on the ball surface (opposite the velocity change).
    contact_x_img: float | None = None
    contact_y_img: float | None = None
    # Leg contacts: how much worse the best part on the other leg fits (ball
    # radii); a side is reported only when this exceeds side_min_margin_radii.
    side_margin_radii: float | None = None
    scope: str = ""  # why the touch is not counted although it is a player contact (out of scope, low confidence)


# Event kinds. Only player contacts count towards the touch total.
EVENT_KINDS = {
    "touch": "ball in flight, struck by a body part, flies on (counted)",
    "launch": "ball at rest or rolling, set in flight by a body part (counted)",
    "trap": "ball in flight, stopped by a body part (e.g. a sole on the ball) (counted)",
    "bounce": "ball in flight, rebounds from the ground (not counted)",
    "landing": "ball in flight comes to rest on the ground without a body part (not counted)",
    "handball": "contact attributed to the arm or hand (not a juggling touch, not counted)",
}
COUNTED_KINDS = ("touch", "launch", "trap")


@dataclass
class Flight:
    index: int
    t_start: float | None  # contact time that launched it
    t_end: float | None  # contact time that ended it
    duration_s: float | None  # video time
    duration_real_s: float | None  # corrected by the slow-motion factor when flagged
    t_apex: float | None
    apex_observed: bool
    apex_height_m: float | None  # apex above launch point, from ball-size scale
    apex_height_sigma_m: float | None
    apex_height_physics_m: float | None  # 0.5 * g * (rise time / k)^2
    px_per_m: float
    px_per_m_sigma: float
    g_rel: float  # apparent gravity / (9.81 * px_per_m) = 1/k^2 for this arc
    k_arc: float | None
    heights_agree: bool | None
    n_points: int
    # Apparent ball size range over the arc (90th / 10th percentile). A large
    # value means the ball changed distance to the camera during the flight,
    # so one pixels-per-metre scale does not hold for the whole arc.
    size_ratio: float | None = None
    depth_change: bool | None = None
    # A flight is terminated when observed contacts bound it at both ends.
    # Unterminated flights (the fit simply ends: ball leaves the frame, track
    # lost, clip ends) have no duration and are left out of flight statistics.
    terminated: bool = False
    end_reason: str = ""
    # Height quality: total 1-sigma combines the scale error, half the
    # ball-size vs physics disagreement and the depth change over the arc.
    apex_extrapolated: bool = False  # apex not sampled (between samples or outside the frame)
    apex_height_total_sigma_m: float | None = None
    height_flags: list[str] = field(default_factory=list)


@dataclass
class AnalysisResult:
    video: str
    # ok | partly_out_of_scope | out_of_scope | partly_unobserved | ball_mostly_untracked |
    # suspect_orientation | no_ball | no_person | insufficient_samples
    status: str
    warnings: list[str]
    video_info: dict
    ball: dict
    frames: int
    duration_s: float
    nominal_fps: float
    frame_dt_median_s: float
    frame_dt_min_s: float
    frame_dt_max_s: float
    detection: dict
    camera_motion: dict
    frame_rate_adequacy: dict
    scale: dict
    touches: list[TouchEvent]
    flights: list[Flight]
    counts: dict[str, int]
    total_touches: int
    bounces: int
    notes: list[str] = field(default_factory=list)
    events_by_kind: dict[str, int] = field(default_factory=dict)
    flight_stats: dict = field(default_factory=dict)
    causal_prediction: dict = field(default_factory=dict)
    scope: dict = field(default_factory=dict)
    event_kinds: dict[str, str] = field(default_factory=lambda: dict(EVENT_KINDS))
    # Non-serialised internals for the overlay.
    physics: PhysicsResult | None = None

    def to_dict(self) -> dict:
        d = asdict(self)
        d.pop("physics", None)
        return d


def ball_circles(fd: FrameData, border_frac: float) -> np.ndarray:
    """(F, 3) image-space ball centre and diameter per frame (NaN where there
    is no detection or the box is cut by the border on both axes)."""
    out = np.full((len(fd.t), 3), np.nan)
    for f in np.nonzero(~np.isnan(fd.ball[:, 0]))[0]:
        c = ball_circle(*fd.ball[f, :4], fd.width, fd.height, border_frac)
        if c is not None:
            out[f] = c
    return out


def build_track(fd: FrameData, border_frac: float) -> Track:
    # Duplicated frames repeat an earlier image under a later timestamp; they
    # would add fake stationary samples, so they are excluded.
    circ = ball_circles(fd, border_frac)
    idx = np.nonzero(~np.isnan(circ[:, 0]) & ~fd.duplicate)[0]
    xs, ys, ds = [], [], []
    for f in idx:
        M = fd.cam[f]
        p = camera.apply(M, circ[f, :2])[0]
        xs.append(p[0])
        ys.append(p[1])
        ds.append(circ[f, 2] * camera.scale_of(M))
    return Track(fd.t[idx].astype(float), np.asarray(xs), np.asarray(ys), np.asarray(ds), idx)


def cam_at(fd: FrameData, tq: float) -> np.ndarray:
    i = int(np.clip(np.searchsorted(fd.t, tq) - 1, 0, len(fd.t) - 1))
    j = min(i + 1, len(fd.t) - 1)
    if j == i or fd.t[j] == fd.t[i]:
        return fd.cam[i]
    u = float(np.clip((tq - fd.t[i]) / (fd.t[j] - fd.t[i]), 0, 1))
    return (1 - u) * fd.cam[i] + u * fd.cam[j]


def to_image(fd: FrameData, tq: float, xy_stab: np.ndarray) -> tuple[np.ndarray, float]:
    M = cam_at(fd, tq)
    Minv = np.linalg.inv(M)
    return camera.apply(Minv, xy_stab)[0], camera.scale_of(Minv)


def detection_stats(fd: FrameData) -> dict:
    n = fd.num_frames
    src = fd.ball_source
    return {
        "frames": n,
        "duplicate_frames": int(fd.duplicate.sum()),
        "frames_with_person": int((fd.n_persons > 0).sum()),
        "frames_with_multiple_persons": int((fd.n_persons > 1).sum()),
        "frames_with_multiple_confident_balls": int((fd.n_balls_confident > 1).sum()),
        "associated_tiled_search": int((src == 2).sum()),
        "raw_full_frame_any_ball_box": int(fd.raw_ball_any.sum()),
        "raw_full_frame_any_ball_rate": float(fd.raw_ball_any.mean()) if n else 0.0,
        "associated_full_frame": int((src == 0).sum()),
        "associated_roi_pass": int((src == 1).sum()),
        "associated_total": int((src >= 0).sum()),
        "associated_rate": float((src >= 0).mean()) if n else 0.0,
        "note": (
            "Rates are over all frames, including frames where the ball is not visible. "
            "'raw_full_frame_any_ball_box' counts frames where the full-frame detector returned "
            "any sports-ball box above threshold (not checked for correctness). 'associated' "
            "counts detector boxes accepted by the tracker; no tracker-predicted positions are counted."
        ),
    }


def analyse(fd: FrameData, ball: BallSpec, cfg: PipelineConfig) -> AnalysisResult:
    pc, ac = cfg.physics, cfg.attribution
    dt = np.diff(fd.t)
    # Sampling interval of distinct images (duplicates removed).
    t_unique = fd.t[~fd.duplicate]
    du = np.diff(t_unique)
    frame_dt = float(np.median(du)) if len(du) else (float(np.median(dt)) if len(dt) else 1 / max(fd.nominal_fps, 1e-6))
    tr = build_track(fd, cfg.detection.border_touch_frac)
    phys = analyse_track(tr, pc, ball.diameter_m, frame_dt)
    k_glob = phys.slowmo_k
    # Ball-size scale error: ball spec, box-edge resolution for this ball's
    # size in pixels, and the detector's measured diameter bias (systematic,
    # not corrected).
    d_med = float(np.median(tr.d)) if len(tr.d) else float("nan")
    px_rel = pc.diameter_resolution_px / d_med if d_med > 0 else float("nan")
    bias_rel = float(cfg.models.diameter_bias_rel)
    scale_rel = float(np.sqrt(ball.rel_uncertainty**2 + (px_rel if np.isfinite(px_rel) else 0) ** 2 + bias_rel**2))
    n_arcs = sum(
        1 for s in phys.segments
        if s.kind == "flight" and len(s.idx) >= 8 and pc.min_rel_gravity <= s.g_rel <= pc.max_rel_gravity
    )  # fmt: skip
    looks_slow = bool(phys.slowmo_consistent and k_glob is not None and k_glob > pc.slowmo_flag_k)
    # Slow motion is flagged only on enough evidence: enough arcs, and an
    # apparent gravity below the flag level by more than 2 sigma of the scale.
    slow_evidence = bool(
        looks_slow
        and n_arcs >= pc.slowmo_min_arcs
        and phys.g_rel_global * (1 + 2 * scale_rel) < 1 / pc.slowmo_flag_k**2
    )
    slowmo = looks_slow and slow_evidence
    notes = list(phys.notes)
    frame_idx = np.arange(fd.num_frames, dtype=float)

    # ---- contacts -> touch events ---------------------------------------
    touches: list[TouchEvent] = []
    contact_to_touch: dict[int, int] = {}
    for ci, c in enumerate(phys.contacts):
        p_img, s_inv = to_image(fd, c.t, np.array([c.x, c.y]))
        r_img = 0.5 * c.d_px * s_inv
        n_slots = fd.kpts.shape[1]
        slots = [interpolate_keypoints(fd.t, fd.kpts, c.t, p) for p in range(n_slots)]
        # Ankle speeds around the contact separate the moving leg from the planted one.
        w = max(ac.motion_window_s, frame_dt)
        motion = [
            ankle_motion(interpolate_keypoints(fd.t, fd.kpts, c.t - w, p), slots[p],
                         interpolate_keypoints(fd.t, fd.kpts, c.t + w, p), 2 * w, 2 * r_img, ac.keypoint_min_score)
            for p in range(n_slots)
        ]  # fmt: skip
        gy = ground_level(fd.kpts, fd.t, c.t, ac.ground_window_s, ac.keypoint_min_score)
        sa = phys.segments[c.before] if c.before is not None else None
        sb = phys.segments[c.after] if c.after is not None else None
        v_in = sa.fit.vel(c.t) if sa is not None and sa.kind == "flight" else None
        v_out = sb.fit.vel(c.t) if sb is not None and sb.kind == "flight" else None
        att: Attribution = attribute(
            p_img, r_img, slots, gy, v_in, v_out, ac, (fd.height, fd.width),
            allow_ground=c.kind != "launch", ankle_motion=motion,
        )  # fmt: skip
        if c.extrap_d > ac.max_extrapolation_diameters:
            # The contact position is extrapolated far from any observed ball
            # position, so any body part there would be a guess.
            att = Attribution("unknown", 0.0, float("nan"), att.label, float("nan"), att.person_index,
                              f"contact {c.extrap_d:.1f} ball diameters from the nearest observation")  # fmt: skip
        if not c.observed:
            att.confidence *= 0.5
            att.notes = "; ".join(x for x in [att.notes, "contact not directly observed"] if x)
        label, side_note = att.label, ""
        if att.person_index is not None and label not in ("unknown", "ground"):
            kp_p = slots[att.person_index]
            chk = side_check(kp_p, label, r_img, ac)
            resolved = side_from_image(kp_p, label, ac) if chk.reason.startswith("legs appear crossed") else None
            if resolved is not None:
                label = f"{resolved}_{label.partition('_')[2]}"
                side_note = "side from the ankle's image position (pose model's leg names swapped)"
            elif not chk.supported:
                # The pose model's side is not reported: it was right in only
                # 3 of 12 such contacts checked by hand.
                label = label.partition("_")[2]
                side_note = chk.reason
            elif np.isfinite(att.side_margin) and att.side_margin < ac.side_min_margin_radii:
                # The other leg explains the contact almost as well: the side
                # would flip with a few pixels of keypoint noise.
                label = label.partition("_")[2]
                side_note = f"other leg almost as close (margin {att.side_margin:.2f} ball radii)"
        part = label.partition("_")[2] if label.startswith(("left_", "right_")) else label
        if part == "arm":
            kind = "handball"
        elif label == "ground":
            kind = "landing" if c.kind == "landing" else "bounce"
        elif c.kind == "landing":
            kind = "trap"
        else:
            kind = c.kind
        dv = (v_out if v_out is not None else 0.0) - (v_in if v_in is not None else 0.0)
        n_dv = float(np.hypot(*dv)) if np.ndim(dv) else 0.0
        cp = p_img - r_img * np.asarray(dv) / n_dv if n_dv > 0 else p_img
        contact_to_touch[ci] = len(touches)
        touches.append(
            TouchEvent(
                index=len(touches), kind=kind, t=round(c.t, 4), t_sigma=round(c.t_sigma, 4),
                frame_float=round(float(np.interp(c.t, fd.t, frame_idx)), 2),
                body_part=label, confidence=round(att.confidence, 3), observed=c.observed,
                x_img=round(float(p_img[0]), 1), y_img=round(float(p_img[1]), 1), r_img=round(r_img, 1),
                gap_radii=round(att.gap_radii, 2), runner_up=att.runner_up, notes=att.notes,
                keypoint_score=None if np.isnan(att.keypoint_score) else round(att.keypoint_score, 3),
                side_note=side_note, counted=kind in COUNTED_KINDS,
                contact_x_img=round(float(cp[0]), 1), contact_y_img=round(float(cp[1]), 1),
                side_margin_radii=None if not np.isfinite(att.side_margin) else round(att.side_margin, 3),
            )
        )  # fmt: skip

    # ---- scope: stretches the counter is not built for -------------------
    sc = cfg.scope
    speed = scope_mod.ball_speed(tr, fd.num_frames)
    k_real = k_glob if slowmo else 1.0
    carries: list[scope_mod.ScopeRange] = []
    posture: list[scope_mod.ScopeRange] = []
    if sc.enabled:
        circ = ball_circles(fd, cfg.detection.border_touch_frac)
        gap, part = scope_mod.body_gap(fd.kpts, circ, ac)
        carries = scope_mod.find_carries(fd.t, speed, gap, part, k_real, ball.diameter_m, sc)
        leg, tilt = scope_mod.posture_metrics(fd.kpts, fd.persons, circ, (fd.width, fd.height), sc,
                                              ac.keypoint_min_score)  # fmt: skip
        posture = scope_mod.find_not_standing(fd.t, leg, tilt, sc)
    fast, adequacy = scope_mod.frame_rate_evidence(
        fd.t, tr, phys, carries, frame_dt, pc.min_samples_per_flight, speed, sc
    )
    tracked = np.isfinite(fd.ball[:, 0])
    untracked: list[scope_mod.ScopeRange] = []
    crowd: list[scope_mod.ScopeRange] = []
    if sc.enabled:
        untracked = scope_mod.find_untracked(fd.t, tracked, frame_dt, pc.min_samples_per_flight)
        near_person, other_ball = scope_mod.crowd_flags(
            fd.ball, fd.persons, fd.cand, fd.t, sc, cfg.detection.acquire_score
        )
        crowd = scope_mod.find_crowd(fd.t, near_person, other_ball, sc)
    ranges = carries + posture + crowd + (fast + untracked if sc.enabled else [])
    uncounted: dict[str, int] = {}
    for tch in touches:
        if not tch.counted:
            continue
        r = scope_mod.range_at(ranges, tch.t, sc.carry_boundary_tol_s)
        if r is not None:
            tch.counted = False
            tch.scope = f"{r.kind}: {r.reason}"
            uncounted[r.reason] = uncounted.get(r.reason, 0) + 1
    scope_info = scope_mod.summary(ranges, fd.t, sc)
    scope_info["uncounted_touches"] = uncounted

    # ---- flights ---------------------------------------------------------
    flights: list[Flight] = []
    start_of = {c.after: c for c in phys.contacts}
    end_of = {c.before: c for c in phys.contacts}
    rel_u = ball.rel_uncertainty
    for si, s in enumerate(phys.segments):
        if s.kind != "flight":
            continue
        cs, ce = start_of.get(si), end_of.get(si)
        t0 = cs.t if cs is not None else None
        t1 = ce.t if ce is not None else None
        terminated = bool(cs is not None and ce is not None and cs.observed and ce.observed)
        if cs is None or ce is None:
            end_reason = (
                "no contact at " + ("start" if cs is None else "end") + " (fit ends: track lost or ball out of frame)"
            )
        elif not (cs.observed and ce.observed):
            end_reason = "contact at " + ("start" if not cs.observed else "end") + " not directly observed"
        else:
            end_reason = ""
        dur = (t1 - t0) if terminated else None
        idx = s.idx
        ds = tr.d[idx]
        # Statistical error of the median diameter (MAD-based) + ball spec.
        mad = float(np.median(np.abs(ds - np.median(ds)))) * 1.4826
        stat = (mad / np.sqrt(len(ds))) / max(s.d_px, 1e-6)
        ppm = s.d_px / ball.diameter_m
        res_rel = pc.diameter_resolution_px / max(s.d_px, 1e-6)
        ppm_rel = float(np.sqrt(stat**2 + rel_u**2 + res_rel**2 + bias_rel**2))
        t_ap = s.fit.apex_time()
        lo = t0 if t0 is not None else tr.t[idx[0]]
        hi = t1 if t1 is not None else tr.t[idx[-1]]
        ap_ok = t_ap is not None and lo <= t_ap <= hi
        ap_obs = bool(ap_ok and np.any(np.abs(tr.t[idx] - t_ap) <= 1.5 * frame_dt))
        h_m = h_sig = h_phys = h_tot = None
        agree = None
        flags: list[str] = []
        p10, p90 = np.percentile(ds, [10, 90])
        size_ratio = float(p90 / p10) if p10 > 0 else None
        depth = None if size_ratio is None else bool(size_ratio > 1 + pc.max_size_variation)
        if ap_ok and t0 is not None:
            dy = float(s.fit.pos(t0)[1] - s.fit.pos(t_ap)[1])
            h_m = dy / ppm
            h_sig = abs(h_m) * ppm_rel
            k_use = k_glob if slowmo else 1.0
            rise = (t_ap - t0) / k_use
            h_phys = 0.5 * G * rise**2
            # Physics height error from the launch-time uncertainty.
            sig_phys = G * rise * (cs.t_sigma / k_use)
            gap = abs(h_phys - h_m)
            # Methods agree when they differ by less than their combined
            # measurement error (2 sigma); no fixed percentage.
            agree = bool(h_m > 0 and gap <= 2 * np.hypot(h_sig, sig_phys))
            depth_term = abs(h_m) * (size_ratio - 1) / 2 if size_ratio is not None else 0.0
            h_tot = float(np.sqrt(h_sig**2 + (gap / 2) ** 2 + depth_term**2))
            if not agree:
                flags.append("ball-size and gravity heights disagree")
        if ap_ok and not ap_obs:
            flags.append("apex not sampled (extrapolated)")
            ap_img, _ = to_image(fd, t_ap, s.fit.pos(t_ap))
            if not (0 <= ap_img[1] < fd.height and 0 <= ap_img[0] < fd.width):
                flags.append("apex outside the frame")
        if depth:
            flags.append("ball distance to camera changed over the arc")
        if not terminated:
            flags.append("unterminated flight: " + end_reason)
        k_arc = float(1 / np.sqrt(s.g_rel)) if s.g_rel > 0 else None
        flights.append(
            Flight(
                index=len(flights), t_start=_r(t0), t_end=_r(t1), duration_s=_r(dur),
                duration_real_s=_r(dur / k_glob) if (dur is not None and slowmo) else _r(dur),
                t_apex=_r(t_ap) if ap_ok else None, apex_observed=ap_obs,
                apex_height_m=_r(h_m, 3), apex_height_sigma_m=_r(h_sig, 3), apex_height_physics_m=_r(h_phys, 3),
                px_per_m=round(ppm, 1), px_per_m_sigma=round(ppm * ppm_rel, 1), g_rel=round(s.g_rel, 4),
                k_arc=_r(k_arc, 3), heights_agree=agree, n_points=len(idx),
                size_ratio=_r(size_ratio, 3), depth_change=depth, terminated=terminated, end_reason=end_reason,
                apex_extrapolated=bool(ap_ok and not ap_obs), apex_height_total_sigma_m=_r(h_tot, 3),
                height_flags=flags,
            )
        )  # fmt: skip

    term = [f for f in flights if f.terminated and f.duration_s is not None]
    clean_h = [f for f in term if f.apex_height_m is not None and not f.apex_extrapolated and not f.depth_change]
    flight_stats = {
        "fitted_flights": len(flights),
        "terminated_flights": len(term),
        "unterminated_flights": len(flights) - len(term),
        "median_duration_s": _r(float(np.median([f.duration_s for f in term]))) if term else None,
        "heights_used": len(clean_h),
        "heights_methods_agree": sum(1 for f in clean_h if f.heights_agree),
        "median_apex_height_m": _r(float(np.median([f.apex_height_m for f in clean_h])), 3) if clean_h else None,
        "note": "Durations use terminated flights only (observed contacts at both ends). "
        "Heights use terminated flights with a sampled apex and no depth change; "
        "'heights_methods_agree' counts those where the ball-size and gravity heights agree within 2 sigma.",
    }
    counts: dict[str, int] = {}
    for tch in touches:
        if not tch.counted:
            continue
        counts[tch.body_part] = counts.get(tch.body_part, 0) + 1
    scale = {
        "method": "ball diameter (per arc, slowest samples) and fitted gravity",
        "g_rel_median": _r(phys.g_rel_global, 4),
        "g_rel_spread_rel": _r(phys.g_rel_spread, 3),
        "scale_agreement_ratio": _r(phys.g_rel_global, 4),
        "scale_agreement_note": (
            "ratio = (fitted gravity in px/s^2) / (9.81 m/s^2 * ball-size scale in px/m). "
            "1.0 means the two metric scales agree for real-time footage; 1/k^2 for slow motion by k."
        ),
        "slowmo_factor_k": _r(k_glob, 3),
        "slowmo_flagged": slowmo,
        # real_time | slow_motion | undetermined (apparent gravity too
        # inconsistent across arcs, or too few arcs, to tell)
        "playback_speed": (
            "undetermined"
            if not (phys.slowmo_consistent and k_glob is not None) or (looks_slow and not slow_evidence)
            else ("slow_motion" if slowmo else "real_time")
        ),
        "slowmo_consistent_across_arcs": bool(phys.slowmo_consistent),
        "arcs_in_gravity_estimate": n_arcs,
        "ball_diameter_rel_uncertainty": round(rel_u, 4),
        "ball_diameter_px_median": _r(d_med, 1),
        "diameter_resolution_rel": _r(px_rel, 4),
        "detector_diameter_bias_rel": round(bias_rel, 4),
        "scale_rel_uncertainty": round(scale_rel, 4),
        "scale_note": (
            "scale_rel_uncertainty combines the ball spec, the box-edge resolution for this ball's size in "
            "pixels and the detector's measured diameter bias (a systematic term; no correction applied); "
            "it is included in every height uncertainty"
        ),
    }
    if slowmo:
        notes.append(
            f"Apparent gravity is consistently {phys.g_rel_global:.2f} x g at ball scale: the clip "
            f"appears to be slow motion by k = {k_glob:.2f}. Real-time durations are video durations / k."
        )
    if looks_slow and not slow_evidence:
        notes.append(
            f"apparent gravity {phys.g_rel_global:.2f} x g suggests slow motion, but the evidence is too weak to "
            f"flag it ({n_arcs} arcs, need {pc.slowmo_min_arcs}; ball-size scale uncertain by {scale_rel:.0%})"
        )
    elif scale["playback_speed"] == "undetermined":
        notes.append(
            "playback speed undetermined: apparent gravity "
            + (f"varies too much between arcs (relative spread {phys.g_rel_spread:.2f} > "
               f"{pc.slowmo_consistency_tol})" if phys.g_rel_spread is not None else "could not be estimated")
            + "; durations are video time and may be slow motion, and heights from gravity are unreliable"
        )  # fmt: skip
    det = detection_stats(fd)
    cam = motion_summary(fd.cam, fd.cam_inliers, fd.width, fd.height, cfg.camera)
    # Frame-rate adequacy from the raw track (scope.frame_rate_evidence),
    # plus the samples per fitted flight for reference.
    n_per = [s.idx.size for s in phys.segments if s.kind == "flight"]
    adequacy["median_samples_per_flight"] = int(np.median(n_per)) if n_per else 0
    warnings = list(fd.info.get("warnings", []))
    status = "ok"
    if det["frames_with_person"] == 0:
        status = "no_person"
        warnings.append("no person detected: body parts cannot be attributed")
    if det["associated_total"] == 0:
        status = "no_ball"
        warnings.append("no ball detected")
    elif not any(s.kind == "flight" for s in phys.segments):
        status = "insufficient_samples"
        warnings.append("no ballistic flight could be fitted")
    # Orientation sanity check: gravity must bend arcs vertically in the
    # image. Strong horizontal curvature means the picture is rotated
    # (content rotated without rotation metadata), and every scale is wrong.
    oos = scope_mod.coverage([r for r in ranges if r.kind == "out_of_scope"], fd.num_frames)
    side_ratio, n_side = sideways_curvature(tr, pc, oos)
    if side_ratio is not None and n_side >= pc.up_check_min_windows and side_ratio > pc.max_sideways_curvature_ratio:
        status = "suspect_orientation"
        warnings.append(
            f"the ball's path curves sideways (median horizontal/vertical curvature {side_ratio:.2f} over "
            f"{n_side} track pieces): the video "
            "is probably rotated without rotation metadata; heights, k and body parts are unreliable"
        )
    down_frac, n_win = gravity_down_fraction(tr, pc)
    if n_win >= pc.up_check_min_windows and down_frac < pc.up_check_min_down_frac:
        status = "suspect_orientation"
        warnings.append(
            f"only {down_frac:.0%} of {n_win} clean curved track pieces bend downwards: the picture is probably "
            "upside down; heights, k, contacts and body parts are unreliable"
        )
    if not adequacy["adequate"]:
        need = adequacy["min_fps_needed"]
        warnings.append(
            "frame rate too low for parts of this clip"
            + (f": ball low points as close as {adequacy['low_point_interval_p10_s']} s apart need about "
               f"{need:.0f} fps" if need else "")
            + "; touches there are low confidence and not counted"
        )  # fmt: skip
    if status == "ok" and sc.enabled:
        out_f, low_f = scope_info["out_of_scope_fraction"], scope_info["low_confidence_fraction"]
        unobs_f = float(scope_mod.coverage(untracked, fd.num_frames).mean()) if fd.num_frames else 0.0
        assoc = float(tracked.mean()) if fd.num_frames else 0.0
        if out_f >= sc.status_out_frac:
            status = "out_of_scope"
        elif unobs_f >= sc.status_out_frac or assoc < 1 - sc.status_out_frac:
            status = "ball_mostly_untracked"
        elif out_f + low_f >= sc.status_partial_frac:
            status = "partly_unobserved" if unobs_f >= out_f + low_f - unobs_f else "partly_out_of_scope"
    if status in ("ball_mostly_untracked", "partly_unobserved"):
        warnings.append(
            f"the ball is tracked in {tracked.mean():.0%} of frames: touches where it is not tracked are not "
            "counted, and the total is a lower bound"
        )
    if np.isfinite(px_rel) and px_rel > pc.small_ball_max_rel_error:
        warnings.append(
            f"the ball is small for the detector (median {d_med:.0f} px): box resolution alone puts "
            f"{px_rel:.0%} on the metric scale; heights carry it in their uncertainty"
        )
    for reason in sorted({r.reason for r in ranges}):
        rr = [r for r in ranges if r.reason == reason]
        secs = sum(r.t_end - r.t_start for r in rr)
        warnings.append(
            f"{reason}: {len(rr)} stretch(es), {secs:.1f} s in total; "
            f"{uncounted.get(reason, 0)} touch(es) there not counted"
        )
    nf = max(det["frames"], 1)
    if det["duplicate_frames"] > 0.05 * nf:
        warnings.append(f"{det['duplicate_frames']} duplicated frames (frame-rate conversion); ignored by the physics")
    if det["frames_with_multiple_persons"] > 0.1 * nf:
        warnings.append("several people in view: the person nearest the ball is analysed")
    if det["frames_with_multiple_confident_balls"] > 0.1 * nf:
        warnings.append("several balls in view: only the tracked ball is analysed")
    if cam["significant"]:
        warnings.append(
            "significant camera motion: compensated with a 2D similarity model; residual errors "
            "(parallax, lens distortion, perspective) bend the fitted arcs"
        )
    if cam["frames_with_weak_estimate_frac"] > 0.2:
        warnings.append("camera-motion estimate weak in many frames (few background features)")
    warnings += notes
    return AnalysisResult(
        video=fd.video, status=status, warnings=warnings, video_info=fd.info,
        ball={"name": ball.name, "diameter_m": round(ball.diameter_m, 4),
              "diameter_range_m": [round(ball.diameter_min_m, 4), round(ball.diameter_max_m, 4)], "note": ball.note},
        frames=fd.num_frames, duration_s=round(float(fd.t[-1]) if len(fd.t) else 0.0, 4),
        nominal_fps=round(fd.nominal_fps, 3), frame_dt_median_s=round(frame_dt, 5),
        frame_dt_min_s=round(float(dt.min()) if len(dt) else 0, 5),
        frame_dt_max_s=round(float(dt.max()) if len(dt) else 0, 5),
        detection=det, camera_motion=cam, frame_rate_adequacy=adequacy, scale=scale, touches=touches,
        flights=flights, counts=counts, total_touches=sum(counts.values()),
        bounces=sum(1 for t in touches if t.kind == "bounce"), notes=notes, physics=phys,
        events_by_kind={k: sum(1 for t in touches if t.kind == k) for k in EVENT_KINDS}, flight_stats=flight_stats,
        scope=scope_info,
        causal_prediction=landing_errors(phys, ball.diameter_m, DEFAULT_NOISE_DIAMETERS, pc.prediction_step_s,
                                         tuple(pc.prediction_bins_s)),
    )  # fmt: skip  # fmt: skip


def gravity_down_fraction(tr: Track, pc) -> tuple[float, int]:
    """Share of short, well-fitted, clearly curved pieces of the raw track
    whose parabola opens towards the bottom of the image (as gravity does),
    and the number of such pieces. Independent of the segmentation, so it
    works even when an inverted picture yields no valid flights."""
    t = tr.t
    votes = []
    if len(t) < 3:
        return 1.0, 0
    span = pc.up_check_window_s
    for t0 in np.arange(t[0], t[-1] - span, span / 3):
        m = (t >= t0) & (t < t0 + span)
        if m.sum() < 6:
            continue
        tau = t[m] - t[m].mean()
        c = np.polyfit(tau, tr.y[m], 2)
        d = float(np.median(tr.d[m]))
        rms = float(np.sqrt(np.mean((np.polyval(c, tau) - tr.y[m]) ** 2))) / d
        if rms < pc.up_check_rms_diameters and abs(c[0]) * span**2 / d > pc.up_check_min_bend_diameters:
            votes.append(c[0] > 0)
    return (float(np.mean(votes)), len(votes)) if votes else (1.0, 0)


def sideways_curvature(tr: Track, pc, exclude: np.ndarray | None = None) -> tuple[float | None, int]:
    """Median |horizontal| / |vertical| curvature over short, well-fitted,
    clearly curved pieces of the raw track (about 0 for an upright camera),
    and the number of pieces used.

    Like :func:`gravity_down_fraction` this does not use the segmentation:
    the segmentation assumes vertical gravity, and nearly straight segments
    (a ball carried or rolled along the body) give a ratio of two noise
    values. A piece counts when both axes are fitted within
    ``up_check_rms_diameters`` and the larger curvature moves the ball by at
    least ``orientation_min_bend_diameters`` over the window. Pieces touching
    frames in ``exclude`` (out-of-scope stretches: carries, a player not
    standing) are skipped, since only free flight shows gravity."""
    t = tr.t
    ratios = []
    if len(t) < 3:
        return None, 0
    span = pc.up_check_window_s
    for t0 in np.arange(t[0], t[-1] - span, span / 3):
        m = (t >= t0) & (t < t0 + span)
        if m.sum() < 6 or (exclude is not None and exclude[tr.frame[m]].any()):
            continue
        tau = t[m] - t[m].mean()
        cx = np.polyfit(tau, tr.x[m], 2)
        cy = np.polyfit(tau, tr.y[m], 2)
        d = float(np.median(tr.d[m]))
        rx = np.sqrt(np.mean((np.polyval(cx, tau) - tr.x[m]) ** 2)) / d
        ry = np.sqrt(np.mean((np.polyval(cy, tau) - tr.y[m]) ** 2)) / d
        bend = max(abs(cx[0]), abs(cy[0])) * (0.5 * span) ** 2 / d
        if max(rx, ry) < pc.up_check_rms_diameters and bend >= pc.orientation_min_bend_diameters and cy[0] != 0:
            ratios.append(abs(cx[0]) / abs(cy[0]))
    return (float(np.median(ratios)), len(ratios)) if ratios else (None, 0)


def _r(v: float | None, nd: int = 4) -> float | None:
    return None if v is None else round(float(v), nd)
