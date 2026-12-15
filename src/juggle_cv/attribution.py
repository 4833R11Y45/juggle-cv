"""Stage 3: which body part touched the ball.

At the contact time the keypoints are interpolated between the two
neighbouring frames. Each body part is modelled as a set of 2D segments (or a
disc for the head, a polygon for the chest) with a thickness expressed in
ball radii, so the geometry scales with the ball and no pixel constants are
needed. The part with the smallest surface gap to the ball wins; if nothing
is within ``max_gap_radii`` the answer is ``unknown``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .config import AttributionConfig
from .models.rtmpose import KP

SIDES = ("left", "right")

# Body part -> segments (keypoint a, keypoint b, fraction of a->b used).
# The shin stops short of the ankle: in juggling, a contact at the lower shin
# or ankle is an instep (foot) contact, and the ankle keypoint is where the
# foot segments start. This split is a modelling choice, not a measurement.
SHIN_FRACTION = 0.7
CHEST_FRACTION = 0.55  # chest polygon: shoulders down to this fraction of the way to the hips
CONF_WEIGHTS = (0.55, 0.45)  # confidence = w0 * closeness + w1 * margin over the runner-up
MARGIN_SCALE_RADII = 0.75  # cost margin (ball radii) that counts as an unambiguous winner
PART_SEGMENTS: dict[str, list[tuple[str, str, float]]] = {
    "foot": [("ankle", "heel", 1.0), ("ankle", "big_toe", 1.0), ("ankle", "small_toe", 1.0),
             ("heel", "big_toe", 1.0), ("big_toe", "small_toe", 1.0), ("ankle", "knee", 1.0 - SHIN_FRACTION)],
    "shin": [("knee", "ankle", SHIN_FRACTION)],
    "thigh": [("hip", "knee", 1.0)],
    # A contact on the arm is a handball, not a juggling touch; modelling the
    # arm keeps such contacts from being forced onto the thigh or chest.
    "arm": [("shoulder", "elbow", 1.0), ("elbow", "wrist", 1.0)],
}  # fmt: skip
LEG_PARTS = ("foot", "shin", "thigh")
HEAD_KPS = ["nose", "left_eye", "right_eye", "left_ear", "right_ear", "head"]

ALL_LABELS = [
    "left_foot", "right_foot", "left_shin", "right_shin", "left_thigh", "right_thigh",
    "foot", "shin", "thigh",  # side not supported by the image
    "head", "chest", "left_shoulder", "right_shoulder", "left_arm", "right_arm", "arm", "ground", "unknown",
]  # fmt: skip


@dataclass
class Attribution:
    label: str
    confidence: float
    gap_radii: float  # surface gap of the winning part (ball radii), nan if unknown
    runner_up: str | None
    runner_up_gap: float
    person_index: int | None
    notes: str = ""
    keypoint_score: float = float("nan")  # lowest score among the keypoints defining the chosen part
    # For a leg part: cost of the best part on the other leg minus the winner's
    # cost (ball radii). A small margin means the side can flip with a few
    # pixels of keypoint noise.
    side_margin: float = float("nan")


def _point_seg_dist(p: np.ndarray, a: np.ndarray, b: np.ndarray) -> tuple[float, np.ndarray]:
    ab = b - a
    denom = float(ab @ ab)
    u = 0.0 if denom < 1e-9 else float(np.clip((p - a) @ ab / denom, 0, 1))
    q = a + u * ab
    return float(np.linalg.norm(p - q)), q


def _point_poly_dist(p: np.ndarray, poly: np.ndarray) -> tuple[float, np.ndarray]:
    import cv2

    inside = cv2.pointPolygonTest(poly.astype(np.float32).reshape(-1, 1, 2), (float(p[0]), float(p[1])), False)
    if inside >= 0:
        return 0.0, p.copy()
    best = (np.inf, p)
    for i in range(len(poly)):
        d, q = _point_seg_dist(p, poly[i], poly[(i + 1) % len(poly)])
        if d < best[0]:
            best = (d, q)
    return best


def interpolate_keypoints(t: np.ndarray, kpts: np.ndarray, tq: float, person: int = 0) -> np.ndarray:
    """Linearly interpolate (26, 3) keypoints of one person slot at time tq."""
    i = int(np.searchsorted(t, tq) - 1)
    i = int(np.clip(i, 0, len(t) - 1))
    j = min(i + 1, len(t) - 1)
    ki, kj = kpts[i, person], kpts[j, person]
    if j == i or t[j] == t[i]:
        return ki.copy()
    u = float(np.clip((tq - t[i]) / (t[j] - t[i]), 0, 1))
    if np.isnan(ki).all():
        return kj.copy()
    if np.isnan(kj).all():
        return ki.copy()
    out = (1 - u) * ki + u * kj
    out[:, 2] = np.minimum(ki[:, 2], kj[:, 2])
    return out


def part_gaps(
    kp: np.ndarray, ball: np.ndarray, r: float, cfg: AttributionConfig
) -> dict[str, tuple[float, np.ndarray, float]]:
    """Surface gap (in ball radii), closest point and the lowest score of the
    keypoints that define it, for every visible part. Only keypoints at or
    above ``cfg.keypoint_min_score`` are used."""
    thr = cfg.keypoint_min_score
    ok = lambda n: kp[KP[n], 2] >= thr and not np.isnan(kp[KP[n], 0])  # noqa: E731
    xy = lambda n: kp[KP[n], :2]  # noqa: E731
    sc = lambda *ns: float(min(kp[KP[n], 2] for n in ns))  # noqa: E731
    gaps: dict[str, tuple[float, np.ndarray, float]] = {}
    for side in SIDES:
        for part, pairs in PART_SEGMENTS.items():
            best = (np.inf, ball, 0.0)
            for na, nb, frac in pairs:
                a, b = f"{side}_{na}", f"{side}_{nb}"
                if ok(a) and ok(b):
                    pa, pb = xy(a), xy(b)
                    d, q = _point_seg_dist(ball, pa, pa + frac * (pb - pa))
                    if d < best[0]:
                        best = (d, q, sc(a, b))
            if np.isfinite(best[0]):
                ht = cfg.half_thickness_radii[part]
                gaps[f"{side}_{part}"] = (best[0] / r - 1.0 - ht, best[1], best[2])
        sh = f"{side}_shoulder"
        if ok(sh):
            d = float(np.linalg.norm(ball - xy(sh)))
            gaps[sh] = (d / r - 1.0 - cfg.half_thickness_radii["shoulder"], xy(sh), sc(sh))
    head_ok = [n for n in HEAD_KPS if ok(n)]
    if len(head_ok) >= 2:
        c = np.mean([xy(n) for n in head_ok], 0)
        d = float(np.linalg.norm(ball - c))
        gaps["head"] = (d / r - 1.0 - cfg.head_radius_radii, c, sc(*head_ok))
    names = ["left_shoulder", "right_shoulder", "right_hip", "left_hip"]
    if all(ok(n) for n in names):
        ls, rs, rh, lh = (xy(n) for n in names)
        # Chest: shoulders down to CHEST_FRACTION of the way to the hips.
        poly = np.array([ls, rs, rs + CHEST_FRACTION * (rh - rs), ls + CHEST_FRACTION * (lh - ls)])
        d, q = _point_poly_dist(ball, poly)
        gaps["chest"] = (d / r - 1.0 - cfg.half_thickness_radii["chest"], q, sc(*names))
    return gaps


def ground_level(kpts: np.ndarray, t: np.ndarray, tq: float, window_s: float, thr: float) -> float | None:
    """Image y of the ground near time tq: lowest visible heel/toe of the
    player(s) within a time window (the standing foot is on the ground)."""
    m = np.abs(t - tq) <= window_s
    if not m.any():
        return None
    ids = [
        KP[n] for n in ("left_heel", "right_heel", "left_big_toe", "right_big_toe", "left_small_toe", "right_small_toe")
    ]
    k = kpts[m][:, :, ids]  # (f, P, 6, 3)
    good = k[..., 2] >= thr
    if not good.any():
        return None
    return float(np.nanmax(np.where(good, k[..., 1], np.nan)))


def _is_planted(motion: dict[str, tuple[float, float]], side: str, r_px: float, cfg: AttributionConfig) -> bool:
    """The standing leg: slow, slower than the other ankle, and either clearly
    lower in the image (on the ground) or much slower than the other ankle."""
    other = "right" if side == "left" else "left"
    (v_me, y_me), (v_ot, y_ot) = motion.get(side, (np.nan, np.nan)), motion.get(other, (np.nan, np.nan))
    if not all(np.isfinite([v_me, y_me, v_ot, y_ot])):
        return False
    lower = (y_me - y_ot) / r_px >= cfg.planted_lower_radii
    much_slower = v_ot >= cfg.planted_speed_ratio * v_me
    return bool(v_me < cfg.planted_speed_diameters_per_s and v_me < v_ot and (lower or much_slower))


def ankle_motion(
    kp_before: np.ndarray, kp_at: np.ndarray, kp_after: np.ndarray, dt: float, d_px: float, thr: float
) -> dict[str, tuple[float, float]]:
    """Per leg: ankle speed in ball diameters per second between two keypoint
    sets ``dt`` seconds apart, and ankle image y at the contact (NaN when an
    ankle is not visible)."""
    out = {}
    for side in SIDES:
        k = KP[f"{side}_ankle"]
        a, b, c = kp_before[k], kp_after[k], kp_at[k]
        ok = a[2] >= thr and b[2] >= thr and c[2] >= thr and not np.isnan([a[0], b[0], c[0]]).any()
        v = float(np.hypot(*(b[:2] - a[:2])) / dt / d_px) if ok and dt > 0 else float("nan")
        out[side] = (v, float(c[1]) if ok else float("nan"))
    return out


@dataclass
class SideCheck:
    supported: bool
    reason: str


def side_check(kp: np.ndarray, label: str, r_px: float, cfg: AttributionConfig) -> SideCheck:
    """Is the left/right of a limb label supported by the image?

    Not supported when the player is side-on (hips not separated relative to
    the torso, or the thigh when the shoulders are out of frame), when the
    two legs' relevant points are not separated, or when the legs appear
    crossed relative to the hips. A crossed appearance is the typical sign of
    the pose model swapping the legs, though a real crossover kick looks the
    same; either way the side cannot be trusted from one image.
    """
    side, _, part = label.partition("_")
    if side not in SIDES or part not in LEG_PARTS + ("arm",):
        return SideCheck(True, "")
    thr = cfg.keypoint_min_score
    ok = lambda n: kp[KP[n], 2] >= thr and not np.isnan(kp[KP[n], 0])  # noqa: E731
    if not (ok("left_hip") and ok("right_hip")):
        return SideCheck(False, "hips not visible")
    hip_dx = kp[KP["left_hip"], 0] - kp[KP["right_hip"], 0]
    hip_mid = 0.5 * (kp[KP["left_hip"], :2] + kp[KP["right_hip"], :2])
    if ok("left_shoulder") and ok("right_shoulder"):
        sh_dx = kp[KP["left_shoulder"], 0] - kp[KP["right_shoulder"], 0]
        ref = np.hypot(*(hip_mid - 0.5 * (kp[KP["left_shoulder"], :2] + kp[KP["right_shoulder"], :2])))
        if np.sign(hip_dx) != np.sign(sh_dx):
            return SideCheck(False, "shoulders and hips face different ways (twisting)")
    else:
        # Lower-body framing: the thigh length stands in for the torso length.
        knees = [kp[KP[f"{sd}_knee"], :2] for sd in SIDES if ok(f"{sd}_knee")]
        if not knees:
            return SideCheck(False, "no torso or thigh visible")
        ref = float(np.mean([np.hypot(*(k - hip_mid)) for k in knees]))
    if abs(hip_dx) < cfg.profile_hip_frac * ref:
        return SideCheck(False, "player side-on to the camera")
    if part == "arm":
        return SideCheck(True, "")
    distal = "knee" if part == "thigh" else "ankle"
    if not (ok(f"left_{distal}") and ok(f"right_{distal}")):
        return SideCheck(False, f"other {distal} not visible")
    leg_dx = kp[KP[f"left_{distal}"], 0] - kp[KP[f"right_{distal}"], 0]
    if abs(leg_dx) < cfg.leg_separation_radii * r_px:
        return SideCheck(False, "legs overlap in the image")
    if np.sign(leg_dx) != np.sign(hip_dx):
        return SideCheck(False, "legs appear crossed (possible left/right swap by the pose model)")
    return SideCheck(True, "")


def facing_camera(kp: np.ndarray, cfg: AttributionConfig) -> int:
    """+1 if the player faces the camera, -1 if turned away, 0 if unclear.

    Three cues vote: hip order, shoulder order (the player's left on the image
    right means facing the camera) and the face (nose and both eyes visible:
    facing; none of them but an ear or the head visible: turned away). At
    least two cues must be present and all present cues must agree.
    """
    thr = cfg.keypoint_min_score
    ok = lambda n: kp[KP[n], 2] >= thr and not np.isnan(kp[KP[n], 0])  # noqa: E731
    votes = []
    for a, b in (("left_hip", "right_hip"), ("left_shoulder", "right_shoulder")):
        if ok(a) and ok(b):
            votes.append(int(np.sign(kp[KP[a], 0] - kp[KP[b], 0])))
    face = [ok(n) for n in ("nose", "left_eye", "right_eye")]
    if all(face):
        votes.append(1)
    elif not any(face) and (ok("left_ear") or ok("right_ear") or ok("head")):
        votes.append(-1)
    votes = [v for v in votes if v != 0]
    if len(votes) >= 2 and all(v == votes[0] for v in votes):
        return votes[0]
    return 0


def side_from_image(kp: np.ndarray, label: str, cfg: AttributionConfig) -> str | None:
    """Side of a foot/shin label from the image position of its ankle.

    Used when the legs appear crossed relative to the hips, the usual sign of
    the pose model swapping the leg names: the hips (confirmed by the
    shoulders or face, see :func:`facing_camera`) are trusted, and the
    contacting ankle's position left or right of the other ankle gives the
    player's side. Returns None when the facing direction is unclear.
    """
    side, _, part = label.partition("_")
    if side not in SIDES or part not in ("foot", "shin"):
        return None
    fc = facing_camera(kp, cfg)
    if fc == 0:
        return None
    other = "right" if side == "left" else "left"
    image_right = kp[KP[f"{side}_ankle"], 0] > kp[KP[f"{other}_ankle"], 0]
    # Facing the camera, the image right is the player's left.
    return ("left" if image_right else "right") if fc == 1 else ("right" if image_right else "left")


def attribute(
    ball_xy: np.ndarray,
    r_px: float,
    kp_slots: list[np.ndarray],
    ground_y: float | None,
    v_in: np.ndarray | None,
    v_out: np.ndarray | None,
    cfg: AttributionConfig,
    frame_hw: tuple[int, int],
    allow_ground: bool = True,
    ankle_motion: list[dict[str, tuple[float, float]] | None] | None = None,
) -> Attribution:
    """Choose the body part for one contact.

    ``kp_slots`` are interpolated keypoints for each tracked person slot; the
    person whose nearest part is closest to the ball is used.
    """
    h, w = frame_hw
    # A contact outside the image cannot be attributed from what is visible.
    if not (0 <= ball_xy[0] < w and 0 <= ball_xy[1] < h):
        return Attribution("unknown", 0.0, float("nan"), None, float("nan"), None, "contact outside the frame")
    best_person, best_gaps = None, {}
    best_cost = np.inf
    for pi, kp in enumerate(kp_slots):
        if kp is None or np.isnan(kp).all():
            continue
        kp = kp.copy()
        outside = (kp[:, 0] < 0) | (kp[:, 0] >= w) | (kp[:, 1] < 0) | (kp[:, 1] >= h)
        kp[outside, 2] = 0.0  # keypoints guessed outside the image are not evidence
        g = part_gaps(kp, ball_xy, r_px, cfg)
        if g:
            c = min(v[0] for v in g.values())
            if c < best_cost:
                best_cost, best_person, best_gaps = c, pi, g
    notes = []
    # Ground: ball bottom at the level of the standing feet. A ball whose
    # bottom is far below the feet in the image is nearer the camera than the
    # player, so the feet do not tell where its ground contact is.
    bottom = ball_xy[1] + r_px
    on_ground = (
        allow_ground
        and ground_y is not None
        and ground_y - cfg.ground_tol_radii * r_px <= bottom <= ground_y + cfg.ground_below_feet_max_radii * r_px
    )
    # The impulse on the ball points from the body to the ball, so the contact
    # point on the ball surface lies opposite the velocity change. Without
    # both velocities the ball centre is used.
    probe = ball_xy
    if v_in is not None and v_out is not None:
        dv = np.asarray(v_out, float) - np.asarray(v_in, float)
        n_dv = float(np.linalg.norm(dv))
        if n_dv > 1e-9:
            probe = ball_xy - r_px * dv / n_dv
    costs: dict[str, float] = {}
    for name, (gap, q, _) in best_gaps.items():
        # Overlap in 2D (gap < 0) is normal for a contact seen from the front;
        # among overlapping parts the one whose axis passes nearest the
        # estimated contact point wins (small tie-break term).
        cost = max(gap, 0.0) + cfg.overlap_tiebreak * float(np.linalg.norm(probe - q)) / r_px
        side, _, part = name.partition("_")
        if part in ("foot", "shin") and ankle_motion is not None and best_person is not None:
            mo = ankle_motion[best_person]
            if mo is not None and _is_planted(mo, side, r_px, cfg):
                cost += cfg.planted_penalty_radii
        if name != "chest":
            n = ball_xy - q
            nn = np.linalg.norm(n)
            if nn > 1e-6 and n[1] / nn > 0.5:  # ball clearly below the part
                cost += cfg.wrong_side_penalty
        costs[name] = cost
    if on_ground:
        # A foot within contact range wins over the ground (a flick from the
        # ground or a foot trapping the ball); a bounce has no foot that close.
        foot_gap = min(best_gaps.get(f"{sd}_foot", (np.inf, None, 0.0))[0] for sd in SIDES)
        costs["ground"] = 0.0 if foot_gap > cfg.foot_contact_gap_radii else cfg.max_gap_radii * 0.9
    if not costs:
        return Attribution("unknown", 0.0, float("nan"), None, float("nan"), None, "no visible keypoints")
    ranked = sorted(costs.items(), key=lambda kv: kv[1])
    label, c1 = ranked[0]
    runner, c2 = ranked[1] if len(ranked) > 1 else (None, np.inf)
    if c1 > cfg.max_gap_radii:
        return Attribution("unknown", 0.0, float(c1), label, float(c1), best_person, "nearest part too far")
    base = 1.0 - c1 / cfg.max_gap_radii
    margin = float(np.clip((c2 - c1) / MARGIN_SCALE_RADII, 0, 1)) if np.isfinite(c2) else 1.0
    conf = CONF_WEIGHTS[0] * base + CONF_WEIGHTS[1] * margin
    # Direction sanity: a juggling touch sends a descending ball upwards.
    if v_in is not None and v_out is not None and label != "ground":
        if not (v_in[1] > 0 and v_out[1] < 0):
            conf *= 0.7
            notes.append("ball not reversed vertically")
    # Ball cut by the frame border: a hidden body part could be the real contact.
    edge = min(ball_xy[0], ball_xy[1], w - ball_xy[0], h - ball_xy[1]) / r_px
    if edge < cfg.border_margin_radii:
        conf *= 0.6
        notes.append("contact at frame border")
    kp_score = best_gaps[label][2] if label in best_gaps else float("nan")
    side_margin = float("nan")
    side, _, part = label.partition("_")
    if side in SIDES and part in LEG_PARTS:
        other = "right" if side == "left" else "left"
        c_other = min((c for n, c in costs.items() if n.startswith(other + "_") and n.partition("_")[2] in LEG_PARTS),
                      default=np.inf)  # fmt: skip
        side_margin = float(c_other - c1)
    return Attribution(
        label,
        float(np.clip(conf, 0, 1)),
        float(c1),
        runner,
        float(c2),
        best_person,
        "; ".join(notes),
        kp_score,
        side_margin,
    )
