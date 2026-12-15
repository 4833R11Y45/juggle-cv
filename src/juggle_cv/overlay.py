"""Stage 4: annotated video.

Geometry (skeleton, ball, trail, fitted arc) is drawn with OpenCV anti-aliased
primitives; text is rendered with Pillow onto small patches and alpha-blended,
which gives proper fonts without converting the whole frame every time.
The output keeps the source resolution, frame count and timestamps.
"""

from __future__ import annotations

import warnings
from fractions import Fraction
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from . import camera
from .analysis import AnalysisResult, ball_circles, cam_at
from .config import OverlayConfig, PipelineConfig
from .inference import FrameData
from .models.rtmpose import KP
from .physics import DEFAULT_NOISE_DIAMETERS
from .prediction import causal_fit, crossing_time
from .video_io import VideoInfo, VideoWriter, probe, read_frames

# BGR colours.
PART_COLOURS: dict[str, tuple[int, int, int]] = {
    "left_foot": (255, 191, 0),
    "right_foot": (0, 140, 255),
    "foot": (190, 190, 120),
    "left_shin": (255, 220, 120),
    "right_shin": (90, 180, 255),
    "shin": (200, 200, 150),
    "left_thigh": (230, 120, 60),
    "right_thigh": (40, 90, 230),
    "thigh": (160, 130, 120),
    "head": (120, 230, 120),
    "chest": (200, 120, 230),
    "left_shoulder": (180, 200, 255),
    "right_shoulder": (170, 170, 250),
    "left_arm": (80, 80, 255),
    "right_arm": (80, 80, 255),
    "arm": (80, 80, 255),
    "ground": (150, 150, 150),
    "unknown": (210, 210, 210),
}
LEFT_C, RIGHT_C, MID_C = (255, 200, 60), (40, 150, 255), (235, 235, 235)
BALL_C = (60, 255, 255)
ARC_C = (255, 255, 255)
PANEL_BG = (20, 20, 24)
SCOPE_C = (90, 200, 255)  # BGR amber: stretches not counted (out of scope / low confidence)
# Layout sizes are given for a 1080-pixel short side and scaled linearly with
# the frame (1080 is only the reference unit, not an assumed resolution).
LAYOUT_REF_PX = 1080.0
MIN_LAYOUT_SCALE, MAX_LAYOUT_SCALE = 0.55, 4.0
ARC_SAMPLES = 120  # points used to draw a fitted arc
CAUSAL_HORIZON_S = 1.5  # longest dashed prediction drawn (video seconds)
MARKER_RADIUS_FRAC = 0.2  # contact marker dot radius relative to the ball radius
BALL_COVER_WEIGHT = 60.0  # hiding the whole ball costs as much as hiding this many body points
PORTRAIT_HUD_SCALE = 0.75
LEGEND_FONT = 24  # legend text height (reference pixels), readable in a half-size GIF
LABEL_MIN_RADII, LABEL_MAX_RADII = 2.5, 7.0  # label distance from the contact, in ball radii
LABEL_MAX_FRAC = 0.2  # ... and at most this fraction of the frame's short side
TIMELINE_H = 34  # timeline strip height inside the HUD panel (reference pixels)
HUD_SWITCH_LOOKAHEAD_S = 1.0  # a new HUD corner is chosen by its cover over the next second
HUD_MIN_DWELL_S = 0.75  # the HUD stays in a corner at least this long, so it never flickers

SKELETON = [
    ("left_ankle", "left_knee"), ("left_knee", "left_hip"), ("right_ankle", "right_knee"),
    ("right_knee", "right_hip"), ("left_hip", "right_hip"), ("left_shoulder", "left_hip"),
    ("right_shoulder", "right_hip"), ("left_shoulder", "right_shoulder"), ("left_shoulder", "left_elbow"),
    ("right_shoulder", "right_elbow"), ("left_elbow", "left_wrist"), ("right_elbow", "right_wrist"),
    ("left_ankle", "left_heel"), ("left_ankle", "left_big_toe"), ("left_big_toe", "left_small_toe"),
    ("right_ankle", "right_heel"), ("right_ankle", "right_big_toe"), ("right_big_toe", "right_small_toe"),
    ("neck", "head"), ("left_ear", "left_eye"), ("right_ear", "right_eye"), ("left_eye", "nose"), ("right_eye", "nose"),
]  # fmt: skip

Rect = tuple[float, float, float, float]  # x0, y0, x1, y1


def pretty(label: str) -> str:
    """Plain wording for a body-part label. Labels without a side (the side
    could not be told) read just "Foot", "Shin", "Thigh"."""
    if label.endswith("arm"):
        return "Hand/arm"
    if label == "unknown":
        return "Unclear"
    return label.replace("_", " ").capitalize() if label.startswith(("left", "right")) else label.title()


# Bones that belong to each attributed part, per side (used to keep a joint
# that lies on the ball when that part is the one credited with the touch).
THIGH_BONES = {sd: [(f"{sd}_knee", f"{sd}_hip")] for sd in ("left", "right")}
_PART_BONES = {
    "foot": ["ankle_knee", "ankle_heel", "ankle_big_toe", "big_toe_small_toe"],
    "shin": ["ankle_knee"],
    "thigh": ["knee_hip"],
    "arm": ["shoulder_elbow", "elbow_wrist"],
    "shoulder": ["shoulder_elbow", "shoulder_hip"],
}


def touching_bones(label: str) -> set[tuple[str, str]]:
    """Skeleton bones of an attributed part (both sides when the label has no side)."""
    side, _, part = label.partition("_")
    if side not in ("left", "right"):
        side, part = "", label
    sides = [side] if side else ["left", "right"]
    if part == "head":
        return {bn for bn in SKELETON if not bn[0].startswith(("left_s", "right_s", "left_h", "right_h"))
                and any(k in bn[0] for k in ("eye", "ear", "nose", "neck"))}  # fmt: skip
    names = _PART_BONES.get(part, [])
    out = set()
    for sd in sides:
        for nm in names:
            for a, b in SKELETON:
                if a.startswith(sd) and b.startswith(sd) and f"{a[len(sd) + 1 :]}_{b[len(sd) + 1 :]}" == nm:
                    out.add((a, b))
                if a.startswith(sd) and b.startswith(sd) and f"{b[len(sd) + 1 :]}_{a[len(sd) + 1 :]}" == nm:
                    out.add((a, b))
    return out


def _overlap(a: Rect, b: Rect) -> float:
    return max(0.0, min(a[2], b[2]) - max(a[0], b[0])) * max(0.0, min(a[3], b[3]) - max(a[1], b[1]))


@lru_cache(maxsize=32)
def _font(path: str, size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    try:
        return ImageFont.truetype(path, size)
    except OSError:
        return ImageFont.load_default(size=size)


def _blend_patch(img: np.ndarray, patch_rgba: np.ndarray, x: int, y: int) -> None:
    h, w = patch_rgba.shape[:2]
    H, W = img.shape[:2]
    x0, y0, x1, y1 = max(x, 0), max(y, 0), min(x + w, W), min(y + h, H)
    if x1 <= x0 or y1 <= y0:
        return
    p = patch_rgba[y0 - y : y1 - y, x0 - x : x1 - x]
    a = p[:, :, 3:4].astype(np.float32) / 255.0
    roi = img[y0:y1, x0:x1].astype(np.float32)
    img[y0:y1, x0:x1] = (roi * (1 - a) + p[:, :, 2::-1].astype(np.float32) * a).astype(np.uint8)


def text_patch(
    lines: list[tuple[str, int, tuple[int, int, int], bool]],
    cfg: OverlayConfig,
    pad: int,
    bg: tuple[int, int, int] | None,
    bg_alpha: int = 200,
    line_gap: float = 0.35,
    radius: int = 10,
    min_width: int = 0,
    extra_bottom: int = 0,
) -> np.ndarray:
    """Render lines of (text, size, bgr colour, bold) into an RGBA patch."""
    fonts = [_font(cfg.font_bold_path if b else cfg.font_path, s) for _, s, _, b in lines]
    sizes = [f.getbbox(t) for (t, *_), f in zip(lines, fonts)]
    widths = [s[2] - s[0] for s in sizes]
    heights = [ln[1] for ln in lines]
    W = max([min_width] + [w + 2 * pad for w in widths])
    H = int(sum(heights) + line_gap * sum(heights[1:]) + 2 * pad) + extra_bottom
    im = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    dr = ImageDraw.Draw(im)
    if bg is not None:
        dr.rounded_rectangle([0, 0, W - 1, H - 1], radius=radius, fill=(bg[2], bg[1], bg[0], bg_alpha))
    y = pad
    for (t, s, c, _), f, hgt in zip(lines, fonts, heights):
        dr.text((pad, y), t, font=f, fill=(c[2], c[1], c[0], 255), stroke_width=0 if bg else max(1, s // 12),
                stroke_fill=(0, 0, 0, 255))  # fmt: skip
        y += int(hgt * (1 + line_gap))
    return np.array(im)  # writable copy


class OverlayRenderer:
    def __init__(self, fd: FrameData, res: AnalysisResult, cfg: PipelineConfig) -> None:
        self.fd, self.res, self.cfg = fd, res, cfg.overlay
        if self.cfg.arc_mode not in ("causal", "past", "full"):
            raise ValueError(f"overlay.arc_mode must be causal, past or full, not {self.cfg.arc_mode!r}")
        self.ball_d_m = float(res.ball["diameter_m"])
        # Keypoints below the attribution threshold are neither drawn nor used.
        self.kp_min_score = cfg.attribution.keypoint_min_score
        # Same border-aware centre and diameter as the physics track.
        self.circles = ball_circles(fd, cfg.detection.border_touch_frac)
        self.W, self.H = fd.width, fd.height
        self.s = float(np.clip(min(self.W, self.H) / LAYOUT_REF_PX, MIN_LAYOUT_SCALE, MAX_LAYOUT_SCALE))
        self.m = int(24 * self.s)  # margin
        # Portrait frames are narrow: a smaller HUD hides less of the player.
        self.s_hud = self.s * (PORTRAIT_HUD_SCALE if self.H > self.W else 1.0)
        self.phys = res.physics
        self.contact_times = np.array(sorted(c.t for c in self.phys.contacts)) if self.phys else np.empty(0)
        self._hull_cache: dict[int, np.ndarray | None] = {}
        # HUD rows in order of first appearance; they never reorder.
        self.part_rows: list[str] = []
        for tc in res.touches:
            if tc.counted and tc.body_part not in self.part_rows:
                self.part_rows.append(tc.body_part)
        self.has_bounce = any(tc.kind == "bounce" for tc in res.touches)
        self.has_handball = any(tc.kind == "handball" for tc in res.touches)
        self.slow = bool(res.scale.get("slowmo_flagged"))
        self.legend = self._legend_patch()
        # Longest label distance: LABEL_MAX_RADII ball radii, but never more
        # than LABEL_MAX_FRAC of the frame's short side (close-ups have huge balls).
        self.label_cap = LABEL_MAX_FRAC * min(self.W, self.H)
        self._bone_medians()
        self._choose_hud_corners()
        self._place_labels()

    # -------------------------------------------------------------- geometry
    def hull(self, f: int) -> np.ndarray | None:
        """Convex hull of the person's keypoints scoring above the threshold
        (all of them, drawn or not): the region overlays must not cover."""
        if f not in self._hull_cache:
            kp = self.fd.kpts[f, 0]
            ok = (kp[:, 2] >= self.kp_min_score) & ~np.isnan(kp[:, 0])
            pts = kp[ok, :2].astype(np.float32)
            self._hull_cache[f] = cv2.convexHull(pts) if len(pts) >= 3 else None
        return self._hull_cache[f]

    def hull_overlap(self, r: Rect, f: int) -> float:
        """Area (px^2) of the body hull inside rectangle r."""
        h = self.hull(f)
        if h is None:
            return 0.0
        rect = np.array([[r[0], r[1]], [r[2], r[1]], [r[2], r[3]], [r[0], r[3]]], np.float32)
        area, _ = cv2.intersectConvexConvex(rect, h.reshape(-1, 2))
        return float(max(area, 0.0))

    def ball_overlap(self, r: Rect, f: int) -> bool:
        """Does rectangle r touch the ball circle in frame f?"""
        cx, cy, d = self.circles[f]
        if np.isnan(cx):
            return False
        qx, qy = min(max(cx, r[0]), r[2]), min(max(cy, r[1]), r[3])
        return bool(np.hypot(qx - cx, qy - cy) < d / 2)

    def _cover_cost(self, r: Rect, f: int) -> float:
        """How much of the player and ball a panel at r would hide in frame f,
        in units of (100 px at 1080p)^2 of body; hiding the ball costs as much
        as BALL_COVER_WEIGHT such units."""
        unit = (100.0 * self.s) ** 2
        return self.hull_overlap(r, f) / unit + (BALL_COVER_WEIGHT if self.ball_overlap(r, f) else 0.0)

    # -------------------------------------------------------------- HUD
    def _hud_lines(self, t: float, widest: bool = False) -> list[tuple[str, int, tuple[int, int, int], bool]]:
        """HUD rows. Every row that will ever appear has a fixed slot, blank
        until it first has content, so the panel never changes size or order.
        ``widest`` fills every slot with its longest text (for sizing)."""
        s = self.s_hud
        done = [tc for tc in self.res.touches if tc.t <= t] if not widest else list(self.res.touches)
        counts: dict[str, int] = {}
        for tc in done:
            if tc.counted:
                counts[tc.body_part] = counts.get(tc.body_part, 0) + 1
        row = int(24 * s)
        lines = [("JUGGLE ANALYSIS", int(20 * s), (180, 180, 180), True),
                 (f"Touches  {sum(counts.values()):>3}", int(44 * s), (255, 255, 255), True)]  # fmt: skip
        # Fixed rows first (blank until they have content), then one row per
        # body part in order of first appearance, then blank reserve, so no
        # row ever moves.
        if self.res.flights:
            last = [f for f in self.res.flights if f.t_end is not None and f.t_end <= t and f.terminated]
            fl = last[-1] if last else None
            if widest:
                ftxt = "Flight  9.99 s" + ("  (9.99 s real)" if self.slow else "")
                atxt = "Apex  9.99 ± 9.99 m (less certain)"
            else:
                ftxt = atxt = " "
                if fl is not None and fl.duration_s is not None:
                    ftxt = f"Flight  {fl.duration_s:.2f} s"
                    if self.slow and fl.duration_real_s is not None:
                        ftxt += f"  ({fl.duration_real_s:.2f} s real)"
                if fl is not None and fl.apex_height_m is not None and fl.apex_height_total_sigma_m is not None:
                    atxt = f"Apex  {fl.apex_height_m:.2f} ± {fl.apex_height_total_sigma_m:.2f} m"
                    if fl.height_flags:
                        atxt += " (less certain)"
            lines.append((ftxt, row, (255, 255, 255), False))
            lines.append((atxt, row, (255, 255, 255), False))
        if self.slow:
            lines.append((f"Slow motion x{self.res.scale['slowmo_factor_k']:.1f} (estimated)", int(20 * s),
                          (150, 200, 255), False))  # fmt: skip
        rows: list[tuple[str, int, tuple[int, int, int], bool]] = []
        for part in self.part_rows:
            n = counts.get(part, 0)
            if n:
                rows.append((f"{pretty(part):<12} {n:>3}", row, PART_COLOURS.get(part, MID_C), False))
        rows += [(" ", row, MID_C, False)] * (len(self.part_rows) - len(rows))
        # Bounces and hand/arm contacts have their own fixed slots at the end.
        for flag, kind, name, col in ((self.has_bounce, "bounce", "Bounces", PART_COLOURS["ground"]),
                                      (self.has_handball, "handball", "Hand/arm", PART_COLOURS["arm"])):  # fmt: skip
            if flag:
                n = sum(1 for tc in done if tc.kind == kind)
                rows.append((f"{name:<12} {n:>3}" if n else " ", row, col, False))
        return lines + rows

    def _legend_patch(self) -> np.ndarray:
        """Key with line samples: yellow trail, solid fit, dashed prediction, contact dot."""
        fs = max(12, int(LEGEND_FONT * self.s))  # not reduced on portrait frames: it must stay readable
        font = _font(self.cfg.font_path, fs)
        dashed = {"causal": "predicted path", "full": "rest of fitted flight", "past": None}[self.cfg.arc_mode]
        items = [("trail", "ball path seen"), ("solid", "fitted flight")]
        if dashed:
            items.append(("dashed", dashed))
        items.append(("dot", "contact point"))
        sample = int(2.2 * fs)
        gap = int(0.5 * fs)
        row_h = int(1.45 * fs)
        width = max(int(sample + gap + font.getbbox(txt)[2]) for _, txt in items)
        im = Image.new("RGBA", (width + 2, row_h * len(items)), (0, 0, 0, 0))
        dr = ImageDraw.Draw(im)
        lw = max(2, int(0.18 * fs))
        for i, (kind, txt) in enumerate(items):
            y = i * row_h + row_h // 2
            if kind == "trail":
                dr.line([(0, y), (sample, y)], fill=(BALL_C[2], BALL_C[1], BALL_C[0], 255), width=lw)
            elif kind == "solid":
                dr.line([(0, y), (sample, y)], fill=(255, 255, 255, 255), width=lw)
            elif kind == "dashed":
                seg = max(3, sample // 5)
                for x in range(0, sample, 2 * seg):
                    dr.line([(x, y), (min(x + seg, sample), y)], fill=(255, 255, 255, 255), width=lw)
            else:
                rr = max(3, int(0.3 * fs))
                dr.ellipse([sample // 2 - rr, y - rr, sample // 2 + rr, y + rr], fill=(255, 255, 255, 255))
            dr.text((sample + gap, y - fs * 0.6), txt, font=font, fill=(215, 215, 215, 255))
        return np.array(im)

    def _hud_patch(self, t: float) -> np.ndarray:
        """Fixed-size panel: rows, the clip timeline, then the legend."""
        s = self.s_hud
        pad = int(16 * s)
        extra = int(TIMELINE_H * s) + self.legend.shape[0] + pad
        min_w = max(int(300 * s), self.legend.shape[1] + 2 * pad)
        if not hasattr(self, "hud_wh"):
            wide = text_patch(self._hud_lines(t, widest=True), self.cfg, pad=pad, bg=None, min_width=min_w,
                              extra_bottom=extra)  # fmt: skip
            self.hud_wh = (wide.shape[1], wide.shape[0])
        patch = text_patch(self._hud_lines(t), self.cfg, pad=pad, bg=PANEL_BG, bg_alpha=185, radius=int(12 * s),
                           min_width=self.hud_wh[0], extra_bottom=extra)  # fmt: skip
        lh, lw = self.legend.shape[:2]
        y = patch.shape[0] - pad - lh
        roi = patch[y : y + lh, pad : pad + lw].astype(np.float32)
        a = self.legend[:, :, 3:4].astype(np.float32) / 255.0
        roi[:, :, :3] = roi[:, :, :3] * (1 - a) + self.legend[:, :, :3] * a
        roi[:, :, 3:4] = np.maximum(roi[:, :, 3:4], self.legend[:, :, 3:4])
        patch[y : y + lh, pad : pad + lw] = roi.astype(np.uint8)
        return patch

    def _hud_rect(self, corner: str, w: int, h: int) -> Rect:
        x = self.m if corner[1] == "l" else self.W - w - self.m
        y = self.m if corner[0] == "t" else self.H - self.m - h
        return (x, y, x + w, y + h)

    def _choose_hud_corners(self) -> None:
        """Per-frame HUD corner. The corner changes only when the player or
        ball covers the current one, and then moves to the corner least
        covered over the next second, so it does not flicker."""
        n = self.fd.num_frames
        self._hud_patch(0.0)  # sets the fixed panel size
        corners = ("tl", "tr", "bl", "br")
        cost = np.zeros((len(corners), n))
        for f in range(n):
            for ci, c in enumerate(corners):
                cost[ci, f] = self._cover_cost(self._hud_rect(c, *self.hud_wh), f)
        dt = np.median(np.diff(self.fd.t)) if n > 1 else 1.0
        w = max(1, int(round(HUD_SWITCH_LOOKAHEAD_S / max(dt, 1e-6))))
        csum = np.concatenate([np.zeros((len(corners), 1)), np.cumsum(cost, 1)], 1)
        ahead = lambda ci, f: csum[ci, min(n, f + w)] - csum[ci, f]  # noqa: E731
        cur = int(np.argmin([ahead(ci, 0) for ci in range(len(corners))]))
        self.hud_corner = []
        dwell = int(round(HUD_MIN_DWELL_S / max(dt, 1e-6)))
        last_switch = -dwell
        for f in range(n):
            # Covering the ball overrides the dwell time.
            if cost[cur, f] > 0 and (f - last_switch >= dwell or cost[cur, f] >= BALL_COVER_WEIGHT):
                # Prefer corners that are clear now; among them (or all, if
                # none is clear) the one least covered over the next second.
                clear = [ci for ci in range(len(corners)) if cost[ci, f] == 0]
                pool = clear or list(range(len(corners)))
                best = min(pool, key=lambda ci: ahead(ci, f))
                if best != cur and (best in clear or ahead(best, f) < ahead(cur, f)):
                    cur, last_switch = best, f
            self.hud_corner.append(corners[cur])

    def hud_rect(self, f: int) -> Rect:
        return self._hud_rect(self.hud_corner[f], *self.hud_wh)

    # -------------------------------------------------------------- labels
    def _contact_point(self, tch) -> tuple[float, float]:
        cx = tch.contact_x_img if tch.contact_x_img is not None else tch.x_img
        cy = tch.contact_y_img if tch.contact_y_img is not None else tch.y_img
        return float(cx), float(cy)

    def _off_frame(self, tch) -> bool:
        cx, cy = self._contact_point(tch)
        return not (0 <= cx < self.W and 0 <= cy < self.H)

    def label_text(self, tch) -> str:
        if tch.kind in ("bounce", "landing", "handball"):
            return {"bounce": "Bounce", "landing": "Ball lands", "handball": "Hand/arm (not counted)"}[tch.kind]
        if tch.body_part == "unknown":
            text = "Out of view" if self._off_frame(tch) else "Unclear"
        else:
            text = pretty(tch.body_part)
        text += " (trap)" if tch.kind == "trap" else ""
        return text + (" (not counted)" if tch.scope else "")

    def _label_patch(self, tch, alpha: float = 1.0) -> np.ndarray:
        col = PART_COLOURS.get(tch.body_part, PART_COLOURS["unknown"])
        sub = f"#{tch.index + 1}  t = {tch.t:.2f} s"
        return text_patch(
            [(self.label_text(tch), int(30 * self.s), col, True), (sub, int(18 * self.s), (235, 235, 235), False)],
            self.cfg, pad=int(9 * self.s), bg=PANEL_BG, bg_alpha=int(190 * alpha), radius=int(8 * self.s),
        )  # fmt: skip

    def _frames_between(self, t0: float, t1: float) -> np.ndarray:
        return np.nonzero((self.fd.t >= t0 - 1e-9) & (self.fd.t <= t1 + 1e-9))[0]

    def _edge_anchor(self, tch) -> tuple[float, float]:
        """Point on the frame border (inset by the margin) nearest an off-frame contact."""
        cx, cy = self._contact_point(tch)
        return float(np.clip(cx, self.m, self.W - self.m)), float(np.clip(cy, self.m, self.H - self.m))

    def _place_labels(self) -> None:
        """One fixed label position per event, chosen once: inside the frame,
        clear of the HUD, within LABEL_MAX_RADII ball radii of the contact,
        and covering as little of the player's body and the ball as possible
        over the label's lifetime. Off-frame contacts get a label at the
        frame edge next to an arrow."""
        self.labels: dict[int, Rect] = {}
        for tch in self.res.touches:
            p = self._label_patch(tch)
            w, h = p.shape[1], p.shape[0]
            frames = self._frames_between(tch.t, tch.t + self.cfg.touch_flash_seconds)
            avoid_hard: list[Rect] = [self.hud_rect(f) for f in frames]
            cx, cy = self._edge_anchor(tch) if self._off_frame(tch) else self._contact_point(tch)
            best, best_cost = None, np.inf
            for dist in np.linspace(LABEL_MIN_RADII, LABEL_MAX_RADII, 5):
                for ang in np.deg2rad([0, 180, -35, -145, 35, 145, -90, 90]):
                    d = min(dist * tch.r_img, self.label_cap * dist / LABEL_MAX_RADII)
                    ax, ay = cx + d * np.cos(ang), cy + d * np.sin(ang)
                    x0 = ax if np.cos(ang) >= -1e-6 else ax - w
                    y0 = ay - h / 2
                    r = (x0, y0, x0 + w, y0 + h)
                    if r[0] < 0 or r[1] < 0 or r[2] > self.W or r[3] > self.H:
                        continue
                    hard = sum(_overlap(r, a) for a in avoid_hard)
                    soft = sum(self._cover_cost(r, f) for f in frames)
                    cost = hard * 1e3 + soft * 1e2 + 1e-3 * d  # nearest clear spot wins
                    if cost < best_cost:
                        best, best_cost = r, cost
            if best is None:  # no candidate inside the frame: nearest spot to the anchor
                x0 = float(np.clip(cx - w / 2, 0, max(0, self.W - w)))
                y0 = float(np.clip(cy - h - tch.r_img, 0, max(0, self.H - h)))
                best = (x0, y0, x0 + w, y0 + h)
            self.labels[tch.index] = best

    def active_touch(self, t: float):
        """The most recent event still within its fade time (one at a time, so labels never overlap)."""
        live = [tc for tc in self.res.touches if 0 <= t - tc.t <= self.cfg.touch_flash_seconds]
        return live[-1] if live else None

    def layout(self, f: int) -> dict[str, Rect]:
        """Rectangles of the overlay panels in frame f (used for drawing and for the overlap check)."""
        out = {"hud": self.hud_rect(f)}
        tc = self.active_touch(float(self.fd.t[f]))
        if tc is not None:
            out["label"] = self.labels[tc.index]
        return out

    # -------------------------------------------------------------- skeleton
    def _bone_medians(self) -> None:
        """Median length of every bone over the surrounding window, for the
        bone-length plausibility test."""
        kp = self.fd.kpts[:, 0]
        n = len(kp)
        lens = np.full((n, len(SKELETON)), np.nan)
        for bi, (a, b) in enumerate(SKELETON):
            pa, pb = kp[:, KP[a]], kp[:, KP[b]]
            ok = (pa[:, 2] >= self.kp_min_score) & (pb[:, 2] >= self.kp_min_score)
            lens[ok, bi] = np.hypot(pa[ok, 0] - pb[ok, 0], pa[ok, 1] - pb[ok, 1])
        dt = np.median(np.diff(self.fd.t)) if n > 1 else 1.0
        w = max(3, int(round(self.cfg.bone_window_s / max(dt, 1e-6))))
        self.bone_median = np.full_like(lens, np.nan)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            for f in range(n):
                self.bone_median[f] = np.nanmedian(lens[max(0, f - w) : f + w + 1], 0)

    def keypoint_ok(self, f: int, kp: np.ndarray) -> np.ndarray:
        """Per-keypoint drawable mask: score, inside the frame (not clamped to an edge), inside the person box."""
        e = self.cfg.edge_margin_frac * min(self.W, self.H)
        ok = (kp[:, 2] >= self.kp_min_score) & ~np.isnan(kp[:, 0])
        ok &= (kp[:, 0] > e) & (kp[:, 0] < self.W - e) & (kp[:, 1] > e) & (kp[:, 1] < self.H - e)
        b = self.fd.persons[f, 0, :4]
        if not np.isnan(b).any():
            mw, mh = self.cfg.person_box_margin * (b[2] - b[0]), self.cfg.person_box_margin * (b[3] - b[1])
            ok &= (kp[:, 0] > b[0] - mw) & (kp[:, 0] < b[2] + mw) & (kp[:, 1] > b[1] - mh) & (kp[:, 1] < b[3] + mh)
        return ok

    def _leg_runs_off_frame(self, kp: np.ndarray, side: str) -> tuple[bool, bool]:
        """(drop shin and foot, drop thigh) for a leg the pose model has
        extrapolated past the frame edge. A knee in the border band whose
        ankle is not confidently seen, or a straight hip-knee-ankle line
        ending in the band, is where the model draws a leg it cannot see."""
        band = self.cfg.leg_edge_band_frac * min(self.W, self.H)

        def near_edge(p: np.ndarray) -> bool:
            return bool(p[0] < band or p[0] > self.W - band or p[1] < band or p[1] > self.H - band)

        hip, knee, ank = kp[KP[f"{side}_hip"]], kp[KP[f"{side}_knee"]], kp[KP[f"{side}_ankle"]]
        if np.isnan(np.concatenate([hip, knee, ank])).any():
            return False, False
        ankle_seen = ank[2] >= self.kp_min_score
        u, v = knee[:2] - hip[:2], ank[:2] - knee[:2]
        nu, nv = np.hypot(*u), np.hypot(*v)
        straight = bool(nu >= 1 and nv >= 1 and np.degrees(np.arccos(np.clip(np.dot(u, v) / (nu * nv), -1, 1)))
                        < self.cfg.leg_collinear_deg)  # fmt: skip
        drop_lower = near_edge(ank[:2]) and (straight or not ankle_seen)
        drop_upper = near_edge(knee[:2]) and (straight or not ankle_seen)
        return drop_lower or drop_upper, drop_upper

    def bones(self, f: int) -> list[tuple[str, str]]:
        """Bones that pass the plausibility tests in frame f."""
        kp = self.fd.kpts[f, 0]
        if np.isnan(kp).all():
            return []
        ok = self.keypoint_ok(f, kp)
        cx, cy, d = self.circles[f]
        tch = self.active_touch(float(self.fd.t[f]))
        touching = touching_bones(tch.body_part) if tch is not None else set()
        drop: set[tuple[str, str]] = set()
        for side in ("left", "right"):
            lower, upper = self._leg_runs_off_frame(kp, side)
            if lower:
                drop |= {bn for bn in SKELETON if bn[0].startswith(side) and bn not in THIGH_BONES[side]
                         and any(k in bn[0] + bn[1] for k in ("ankle", "heel", "toe"))}  # fmt: skip
            if upper:
                drop.add(THIGH_BONES[side][0])
        out = []
        for bi, (a, b) in enumerate(SKELETON):
            ia, ib = KP[a], KP[b]
            if not (ok[ia] and ok[ib]) or (a, b) in drop:
                continue
            ln = float(np.hypot(*(kp[ia, :2] - kp[ib, :2])))
            on_ball = (
                not np.isnan(cx)
                and min(np.hypot(kp[ia, 0] - cx, kp[ia, 1] - cy), np.hypot(kp[ib, 0] - cx, kp[ib, 1] - cy)) < d / 2
            )
            # A joint inside the ball is usually the pose model locking onto the
            # ball; keep it only for the part credited with the current touch.
            if on_ball and (a, b) not in touching:
                continue
            med = self.bone_median[f, bi]
            if not np.isnan(med) and med > 0 and ln > self.cfg.bone_jump_factor * med:
                continue
            out.append((a, b))
        return out

    def _leg_colours(self, t: float) -> tuple[tuple[int, int, int], tuple[int, int, int]]:
        """Colours for the limbs named left and right. Around a touch whose side
        is uncertain both legs are neutral; when the side was taken from the
        image because the pose model swapped the leg names, the colours swap
        too, so the drawing agrees with the label."""
        tch = self.active_touch(t)
        if tch is not None and tch.body_part in ("foot", "shin", "thigh"):
            return MID_C, MID_C
        if tch is not None and tch.side_note.startswith("side from"):
            return RIGHT_C, LEFT_C
        return LEFT_C, RIGHT_C

    def _skeleton(self, img: np.ndarray, f: int) -> None:
        kp = self.fd.kpts[f, 0]
        th = max(2, int(3 * self.s))
        left_c, right_c = self._leg_colours(float(self.fd.t[f]))
        used = set()
        for a, b in self.bones(f):
            pa, pb = kp[KP[a]], kp[KP[b]]
            used |= {KP[a], KP[b]}
            col = left_c if a.startswith("left") else right_c if a.startswith("right") else MID_C
            cv2.line(img, (int(pa[0]), int(pa[1])), (int(pb[0]), int(pb[1])), (0, 0, 0), th + 2, cv2.LINE_AA)
            cv2.line(img, (int(pa[0]), int(pa[1])), (int(pb[0]), int(pb[1])), col, th, cv2.LINE_AA)
        for i in used:
            cv2.circle(img, (int(kp[i, 0]), int(kp[i, 1])), th + 1, (255, 255, 255), -1, cv2.LINE_AA)

    # -------------------------------------------------------------- pieces
    def _segment_at(self, t: float):
        """Flight segment active at time t (between its contacts)."""
        if self.phys is None:
            return None, None, None
        starts = {c.after: c.t for c in self.phys.contacts}
        ends = {c.before: c.t for c in self.phys.contacts}
        for si, s in enumerate(self.phys.segments):
            if s.kind != "flight":
                continue
            t0 = starts.get(si, float(s._t[s.idx[0]]))
            t1 = ends.get(si, float(s._t[s.idx[-1]]))
            if t0 - 1e-6 <= t <= t1 + 1e-6:
                return s, t0, t1
        return None, None, None

    def _polyline(self, img, pts: np.ndarray, th: int, dashed: bool) -> None:
        if len(pts) < 2:
            return
        if dashed:
            for k in range(0, len(pts) - 1, 2):  # every other sample interval
                cv2.line(img, tuple(pts[k]), tuple(pts[k + 1]), ARC_C, th, cv2.LINE_AA)
        else:
            cv2.polylines(img, [pts.reshape(-1, 1, 2)], False, (0, 0, 0), th + 2, cv2.LINE_AA)
            cv2.polylines(img, [pts.reshape(-1, 1, 2)], False, ARC_C, th, cv2.LINE_AA)

    def _target_height(self, t0: float) -> float | None:
        """Typical contact height (stabilised image y): median over the
        contacts before t0, or the launching contact when it is the first."""
        prev = [c.y for c in self.phys.contacts if c.t <= t0 + 1e-9]
        return float(np.median(prev)) if prev else None

    def _arc(self, img: np.ndarray, M_inv: np.ndarray, seg, t0: float, t1: float, t: float) -> None:
        """Flight arc, by ``overlay.arc_mode``:

        * ``causal``: the fit of this flight's samples seen up to now, drawn
          solid up to the last sample, then a dashed prediction that stops at
          the typical contact height of the earlier touches. It appears only
          once the samples span ``prediction_min_span_s`` and fades in.
          Nothing after now is used.
        * ``past``: the hindsight fit, drawn only up to the last sample seen.
        * ``full``: the hindsight fit of the whole flight; the part after now
          is dashed (this is hindsight, not a prediction).
        """
        th = max(2, int(3 * self.s))
        tr = self.phys.track
        seen = seg.idx[tr.t[seg.idx] <= t + 1e-9]
        if seen.size == 0:
            return
        t_seen = float(tr.t[seen[-1]])
        mode = self.cfg.arc_mode
        alpha = 0.8
        dash = np.empty(0)
        if mode == "causal":
            cf = causal_fit(tr, seg, t, self.ball_d_m, self.phys.g_rel_global, DEFAULT_NOISE_DIAMETERS)
            if cf is None:
                return
            fit = cf.fit
            span = cf.t_last - float(tr.t[seg.idx[0]])
            solid = np.linspace(t0, cf.t_last, ARC_SAMPLES // 2)
            if span >= self.cfg.prediction_min_span_s:
                ramp = (span - self.cfg.prediction_min_span_s) / max(self.cfg.prediction_fade_in_s, 1e-6)
                y_tgt = self._target_height(t0)
                if y_tgt is None:
                    y_tgt = float(fit.pos(t0)[1])
                t_end = crossing_time(fit, y_tgt, cf.t_last)
                if t_end is not None:
                    t_end = min(t_end, cf.t_last + CAUSAL_HORIZON_S)
                    dash = np.linspace(cf.t_last, t_end, ARC_SAMPLES // 2)
                    dash_alpha = 0.8 * float(np.clip(ramp, 0.0, 1.0))
        else:
            fit = seg.fit
            solid = np.linspace(t0, min(t_seen, t1), ARC_SAMPLES // 2)
            if mode == "full" and t < t1:
                dash = np.linspace(t_seen, t1, ARC_SAMPLES // 2)
                dash_alpha = alpha
        overlay = img.copy()
        self._polyline(overlay, camera.apply(M_inv, fit.pos(solid)).astype(np.int32), th, False)
        cv2.addWeighted(overlay, alpha, img, 1 - alpha, 0, img)
        if dash.size and dash_alpha > 0:
            overlay = img.copy()
            self._polyline(overlay, camera.apply(M_inv, fit.pos(dash)).astype(np.int32), th, True)
            cv2.addWeighted(overlay, dash_alpha, img, 1 - dash_alpha, 0, img)

    def _trail(self, img: np.ndarray, M_inv: np.ndarray, t: float) -> None:
        """Detected ball centres since the last contact and within
        ``trail_seconds`` (no fitted or predicted points), so the previous
        flight never shows as part of the current one."""
        tr = self.phys.track if self.phys is not None else None
        if tr is None or len(tr) == 0:
            return
        past = self.contact_times[self.contact_times <= t + 1e-9]
        t_from = max(t - self.cfg.trail_seconds, float(past[-1]) if past.size else -np.inf)
        m = (tr.t <= t + 1e-9) & (tr.t >= t_from)
        if m.sum() < 2:
            return
        pts = camera.apply(M_inv, np.stack([tr.x[m], tr.y[m]], 1))
        ages = (t - tr.t[m]) / self.cfg.trail_seconds
        for i in range(1, len(pts)):
            a = float(1 - ages[i])
            col = tuple(int(c * a + 40 * (1 - a)) for c in BALL_C)
            th = max(1, int((2 + 6 * a) * self.s))
            cv2.line(img, tuple(pts[i - 1].astype(int)), tuple(pts[i].astype(int)), col, th, cv2.LINE_AA)

    def _ball(self, img: np.ndarray, f: int) -> None:
        """Ball outline: the ring is centred on the estimated ball edge, using
        the same centre and diameter that enter the physics track."""
        cx, cy, d = self.circles[f]
        if np.isnan(cx):
            return
        c, r = (int(round(cx)), int(round(cy))), int(round(0.5 * d))
        th = max(2, int(2 * self.s))
        cv2.circle(img, c, r, (0, 0, 0), th + 2, cv2.LINE_AA)
        cv2.circle(img, c, r, BALL_C, th, cv2.LINE_AA)

    def _touch_marker(self, img: np.ndarray, f: int, t: float) -> None:
        """Contact dot on the ball's surface (it moves with the ball while it
        fades) and the label, joined by a leader line of at most
        LABEL_MAX_RADII ball radii. For a contact outside the frame, an arrow
        at the frame edge points to it instead."""
        tch = self.active_touch(t)
        if tch is None:
            return
        a = 1 - (t - tch.t) / self.cfg.touch_flash_seconds
        col = PART_COLOURS.get(tch.body_part, PART_COLOURS["unknown"])
        lab = self.labels[tch.index]
        overlay = img.copy()
        lw = max(1, int(2 * self.s))
        if self._off_frame(tch):
            ex, ey = self._edge_anchor(tch)
            cx, cy = self._contact_point(tch)
            v = np.array([cx - ex, cy - ey])
            v = v / max(np.hypot(*v), 1e-6)
            tail = (int(ex - v[0] * 40 * self.s), int(ey - v[1] * 40 * self.s))
            cv2.arrowedLine(overlay, tail, (int(ex), int(ey)), col, max(2, int(4 * self.s)), cv2.LINE_AA,
                            tipLength=0.4)  # fmt: skip
        else:
            cxb, cyb, d = self.circles[f]
            if not np.isnan(cxb):
                px, py = self._contact_point(tch)
                u = np.array([px - tch.x_img, py - tch.y_img])
                n = np.hypot(*u)
                u = u / n if n > 0 else np.zeros(2)
                c = (int(cxb + u[0] * d / 2), int(cyb + u[1] * d / 2))
                rr = max(3, int(MARKER_RADIUS_FRAC * d / 2))
                lx, ly = float(np.clip(c[0], lab[0], lab[2])), float(np.clip(c[1], lab[1], lab[3]))
                if np.hypot(lx - c[0], ly - c[1]) <= self.label_cap + d / 2:
                    cv2.line(overlay, c, (int(lx), int(ly)), col, lw, cv2.LINE_AA)
                cv2.circle(overlay, c, rr + 2, (0, 0, 0), -1, cv2.LINE_AA)
                cv2.circle(overlay, c, rr, col, -1, cv2.LINE_AA)
        cv2.addWeighted(overlay, a, img, 1 - a, 0, img)
        patch = self._label_patch(tch, a)
        patch[:, :, 3] = (patch[:, :, 3].astype(np.float32) * min(1.0, 2 * a)).astype(np.uint8)
        _blend_patch(img, patch, int(lab[0]), int(lab[1]))

    def _hud(self, img: np.ndarray, f: int, t: float) -> None:
        patch = self._hud_patch(t)
        x0, y0, _, _ = self.hud_rect(f)
        _blend_patch(img, patch, int(x0), int(y0))
        self._timeline(img, (int(x0), int(y0), int(x0) + patch.shape[1], int(y0) + patch.shape[0]), t)

    def _timeline(self, img: np.ndarray, panel: tuple[int, int, int, int], t: float) -> None:
        """Clip timeline with one tick per event, between the rows and the legend."""
        s = self.s_hud
        pad = int(16 * s)
        h = int(12 * s)
        y = int(panel[3] - pad - self.legend.shape[0] - pad // 2 - h)
        x0, x1 = panel[0] + pad, panel[2] - pad
        dur = max(self.res.duration_s, 1e-6)
        cv2.line(img, (x0, y + h // 2), (x1, y + h // 2), (90, 90, 90), max(1, int(2 * s)), cv2.LINE_AA)
        for r in self.res.scope.get("ranges", []):  # stretches not counted
            ra = int(x0 + (x1 - x0) * r["t_start"] / dur)
            rb = max(ra + 1, int(x0 + (x1 - x0) * r["t_end"] / dur))
            cv2.rectangle(img, (ra, y + h // 2 - int(3 * s)), (rb, y + h // 2 + int(3 * s)), SCOPE_C, -1)
        px = int(x0 + (x1 - x0) * min(t / dur, 1))
        cv2.line(img, (x0, y + h // 2), (px, y + h // 2), (200, 200, 200), max(1, int(2 * s)), cv2.LINE_AA)
        for tc in self.res.touches:
            tx = int(x0 + (x1 - x0) * tc.t / dur)
            col = PART_COLOURS.get(tc.body_part, MID_C)
            if tc.t > t:
                col = tuple(int(c * 0.45) for c in col)
            cv2.line(img, (tx, y), (tx, y + h), col, max(2, int(3 * s)), cv2.LINE_AA)
        cv2.line(img, (px, y - int(4 * s)), (px, y + h + int(4 * s)), (255, 255, 255), max(1, int(2 * s)), cv2.LINE_AA)

    # -------------------------------------------------------------- frame
    def draw(self, img: np.ndarray, f: int) -> np.ndarray:
        t = float(self.fd.t[f])
        M_inv = np.linalg.inv(cam_at(self.fd, t))
        self._skeleton(img, f)
        seg, t0, t1 = self._segment_at(t)
        if seg is not None:
            self._arc(img, M_inv, seg, t0, t1, t)
        self._trail(img, M_inv, t)
        self._ball(img, f)
        self._touch_marker(img, f, t)
        self._hud(img, f, t)
        self._scope_banner(img, f)
        return img

    def banner_text(self, f: int) -> str | None:
        """Plain-words notice for a frame inside an out-of-scope or
        low-confidence stretch (touches there are not counted)."""
        for r in self.res.scope.get("ranges", []):
            if r["frame_start"] <= f <= r["frame_end"]:
                if r["kind"] == "out_of_scope":
                    what = "player not standing" if r["reason"] == "not standing" else r["reason"]
                    return f"Not counted: {what}"
                if r["reason"].startswith("touches faster"):
                    return f"Low confidence: touches too fast for {self.res.nominal_fps:.0f} fps"
                return f"Low confidence: {r['reason']}"
        return None

    def _scope_banner(self, img: np.ndarray, f: int) -> None:
        text = self.banner_text(f)
        if text is None:
            return
        patch = text_patch([(text, int(30 * self.s_hud), SCOPE_C, True)], self.cfg, pad=int(10 * self.s_hud),
                           bg=PANEL_BG, bg_alpha=215, radius=int(8 * self.s_hud))  # fmt: skip
        x = (self.W - patch.shape[1]) // 2
        _blend_patch(img, patch, int(max(x, 0)), int(12 * self.s_hud))

    def overlap_report(self) -> dict:
        """Over every frame: frames in which the HUD or a label overlaps the
        convex hull of the person's keypoints (score above the threshold) or
        the ball circle, or is cut by the frame edge."""
        n = self.fd.num_frames
        out: dict = {"frames": n}
        for key in ("hud", "label"):
            body = ball = clipped = 0
            frames_body: list[int] = []
            for f in range(n):
                r = self.layout(f).get(key)
                if r is None:
                    continue
                if self.hull_overlap(r, f) > 0:
                    body += 1
                    frames_body.append(f)
                if self.ball_overlap(r, f):
                    ball += 1
                if r[0] < 0 or r[1] < 0 or r[2] > self.W or r[3] > self.H:
                    clipped += 1
            out[key] = {"over_body_hull": body, "over_ball": ball, "clipped": clipped, "body_frames": frames_body}
        return out


def render_video(
    fd: FrameData,
    res: AnalysisResult,
    out_path: str | Path,
    cfg: PipelineConfig,
    progress: bool = True,
    info: VideoInfo | None = None,
) -> None:
    info = info or probe(fd.video)
    renderer = OverlayRenderer(fd, res, cfg)
    tb = Fraction(fd.time_base_num, fd.time_base_den)
    bar = None
    if progress:
        from tqdm import tqdm

        bar = tqdm(total=fd.num_frames, desc="render", unit="f")
    audio = fd.video if info.has_audio else None
    oc = cfg.overlay
    with VideoWriter(out_path, fd.width, fd.height, tb, fd.nominal_fps, oc.crf, oc.preset, audio_from=audio) as wr:
        for fr in read_frames(fd.video, fd.num_frames, info):
            img = renderer.draw(fr.image, fr.index)
            wr.write(img, int(fd.pts[fr.index]))
            if bar is not None:
                bar.update(1)
    if bar is not None:
        bar.close()


def render_still(fd: FrameData, res: AnalysisResult, frame_index: int, cfg: PipelineConfig) -> np.ndarray:
    renderer = OverlayRenderer(fd, res, cfg)
    for fr in read_frames(fd.video, frame_index + 1):
        if fr.index == frame_index:
            return renderer.draw(fr.image, fr.index)
    raise IndexError(frame_index)
