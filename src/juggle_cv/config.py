"""Pipeline configuration.

Every threshold used by the pipeline lives here, grouped by stage. Values can be
overridden from a YAML file (see ``configs/default.yaml``) or programmatically.
Distances that depend on image scale are expressed in ball diameters or ball
radii, never in raw pixels, so the same configuration works for close-ups and
wide shots.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields, is_dataclass
from pathlib import Path
from typing import Any

import yaml


@dataclass
class ModelConfig:
    model_dir: str = "models"
    # Named profile from configs/profiles.yaml that set the values below
    # (pretrained | accurate | mobile | mobile_split | any profile added there).
    # The built-in defaults are the `pretrained` profile.
    profile: str = "pretrained"
    detector: str = "yolox_m"  # ONNX file stem in model_dir
    pose: str = "rtmpose_m_halpe26_256x192"
    device: str = "auto"  # auto | cuda | cpu
    threads: int = 0  # ONNX Runtime intra-op threads; 0 = runtime default (all cores)
    # Detector output class index of each object the pipeline needs. COCO-80
    # YOLOX: person 0, sports ball 32; a two-class football detector would
    # use e.g. {ball: 0, person: 1}. Comes from the model card, via the profile.
    detector_classes: dict[str, int] = field(default_factory=lambda: {"person": 0, "ball": 32})
    # Optional separate person detector (ONNX stem in model_dir) and its class
    # indices; empty = the main detector finds people too. With a separate
    # person detector the main one is asked for the ball only.
    person_detector: str = ""
    person_detector_classes: dict[str, int] = field(default_factory=dict)
    # Measured median bias of the detector's ball diameter against an
    # AI agent's readings (model card), added to the height uncertainty as a systematic
    # term. No correction is applied.
    diameter_bias_rel: float = 0.0


@dataclass
class PersonConfig:
    """Person-box propagation (person_track.py). Off by default."""

    propagate: bool = False
    redetect_interval_s: float = 1.0  # run the person detector at least this often
    kp_min_score: float = 0.3  # a keypoint counts as confident from this score
    min_keypoints: int = 8  # fewer confident keypoints (of 26) = pose collapsed, re-detect
    # Box = confident-keypoint extent padded by this fraction of its larger side
    # (the detector's boxes are about 0.03-0.10 of it wider; the rest allows motion).
    box_pad_frac: float = 0.1
    max_size_change: float = 0.4  # box diagonal change frame to frame (relative) = implausible
    min_inside_frac: float = 0.5  # less of the padded box inside the frame = left the frame


@dataclass
class DetectionConfig:
    person_score: float = 0.35
    ball_score: float = 0.15  # full-frame pass; low because the tracker gates it
    acquire_score: float = 0.30  # min score to (re)start a track without a prediction
    nms_iou: float = 0.45
    max_persons_for_pose: int = 2
    # Region-of-interest second pass around the predicted ball position. The
    # crop is resized to the profile's detector input (read from the ONNX file:
    # 640 for YOLOX-S/M, 416 for Tiny), so a small ball is seen up-sampled; the
    # crop is sized in ball diameters, so the ball fills the same fraction of
    # the input whatever the input size.
    roi_enabled: bool = True
    roi_size_in_diameters: float = 5.0  # crop side = this * expected diameter
    roi_min_frac: float = 0.12  # ... but at least this fraction of min(W, H)
    roi_ball_score: float = 0.10
    # If the ball would be smaller than this many pixels in the full-frame
    # detector input, the ROI pass is used for every frame (4K wide shots).
    small_ball_input_px: float = 24.0
    # While no ball is tracked, an overlapping tiled search runs at this
    # interval of video time (seconds), with tiles of about this size relative
    # to the detector input (1.0 = native resolution, no down-sampling).
    tiled_search_interval_s: float = 0.25
    tile_scale: float = 1.5
    # A box edge closer than this fraction of the box size to the image
    # border is treated as cut by the border (see tracking.ball_circle).
    border_touch_frac: float = 0.02


@dataclass
class TrackingConfig:
    # Gate radius in ball diameters: a constant part plus the largest velocity
    # change a touch can cause, times the time since the last measurement.
    gate_base_diameters: float = 1.0
    gate_velocity_diameters_per_s: float = 40.0
    max_size_ratio: float = 1.8  # reject detections whose size differs more
    max_missed_s: float = 0.35  # after this (video time) the track is reacquired
    reacquire_max_dist_person_heights: float = 1.5
    # White-jerk process noise, in ball diameters per s^3.
    process_noise_diameters: float = 60.0
    measurement_noise_diameters: float = 0.08


@dataclass
class CameraConfig:
    enabled: bool = True
    work_width: int = 640  # longer image side used internally for optical flow
    min_background_frac: float = 0.25  # below this, person boxes are not masked
    max_features: int = 400
    min_inliers: int = 25
    # Feature tracking, in pixels of the work_width image (so independent of
    # the source resolution). OpenCV's usual values; quality is relative to
    # the strongest corner.
    ball_mask_pad: float = 0.25  # ball box grown by this fraction of its side before masking
    feature_quality: float = 0.01
    feature_min_distance_px: int = 8
    lk_window_px: int = 21
    lk_pyramid_levels: int = 3
    ransac_reproj_px: float = 1.5
    # Report camera motion as significant above these values.
    significant_shift_frac: float = 0.05  # of the frame diagonal, cumulative
    significant_zoom: float = 0.05  # relative scale change


@dataclass
class PhysicsConfig:
    # Arc fitting. Residual thresholds are in ball diameters, durations in
    # seconds of video time. Sample counts are statistical minimums only.
    min_arc_points: int = 5  # a parabola + linear fit needs >= 5 samples to be checkable
    seed_points: int = 4
    seed_min_duration_s: float = 0.05
    inlier_tol_diameters: float = 0.22
    max_outlier_run_s: float = 0.09  # consecutive misfits tolerated inside an arc
    refine_window_s: float = 0.12  # how far a boundary may move when refined
    max_gap_s: float = 0.6  # gap tolerated inside one arc
    merge_tol_diameters: float = 0.25
    # Plausibility of the fitted gravity, relative to ball-scale gravity
    # g_ball = 9.81 m/s^2 * px_per_m. Apparent gravity is g/k^2 for a slow
    # motion factor k, so it may be much smaller than g_ball.
    min_rel_gravity: float = 0.02  # k up to ~7
    max_rel_gravity: float = 1.6
    # Touch between two arcs: the arcs must meet within this distance.
    touch_meet_tol_diameters: float = 0.8
    touch_search_margin_s: float = 0.08
    # A gap longer than this between two arcs is "unobserved"; no touch emitted.
    max_touch_gap_s: float = 0.7
    # Stall (ball resting / carried): low speed relative to ball size.
    stall_speed_diameters_per_s: float = 1.2
    stall_min_duration_s: float = 0.25
    # A fast arc whose free-fit gravity is out of band stays a flight if its
    # gravity-constrained fit rms is within this factor of the clip's median.
    short_arc_rms_factor: float = 2.5
    # Orientation check: flights whose free-fit horizontal curvature exceeds this
    # fraction of the vertical one (median over flights) flag a rotated picture.
    max_sideways_curvature_ratio: float = 0.5
    # Measured on short pieces of the raw track (as for the upside-down check
    # below) that bend by at least this many ball diameters over the window;
    # nearly straight pieces give a ratio of two noise values.
    orientation_min_bend_diameters: float = 0.2
    # Upside-down check: short windows of the raw track that a parabola fits
    # well (rms below up_check_rms_diameters) and that bend by at least
    # up_check_min_bend_diameters vote on which way gravity points; fewer than
    # up_check_min_down_frac voting "down the image" flags an inverted picture.
    up_check_window_s: float = 0.3
    up_check_rms_diameters: float = 0.05
    up_check_min_bend_diameters: float = 0.2
    up_check_min_down_frac: float = 0.5
    up_check_min_windows: int = 5
    # Causal landing-prediction evaluation (analysis.json 'causal_prediction').
    prediction_step_s: float = 0.02
    prediction_bins_s: list[float] = field(default_factory=lambda: [0.1, 0.2, 0.3, 0.4])
    # Scale estimation.
    apex_fraction: float = 0.4  # use the slowest 40% of samples of an arc
    # Heuristic: apparent ball size varying by more than this fraction over an
    # arc (90th vs 10th percentile) flags a depth change for that flight.
    max_size_variation: float = 0.15
    slowmo_consistency_tol: float = 0.2  # relative spread allowed for a global k
    slowmo_flag_k: float = 1.15  # report slow motion above this factor
    # Slow motion is only flagged on enough evidence: at least this many arcs
    # in the gravity estimate (quartiles need four values), and an apparent
    # gravity below 1/flag_k^2 by more than 2 sigma of the ball-size scale
    # (ball spec, box resolution, detector bias). Otherwise 'undetermined'.
    slowmo_min_arcs: int = 4
    # Ball-size scale: the box edges are located to about this many pixels, so
    # the diameter carries a relative error of resolution_px / diameter_px.
    diameter_resolution_px: float = 1.0
    # Above this relative error from resolution alone the ball is "small for
    # the detector": a warning, and the term is in every height uncertainty.
    small_ball_max_rel_error: float = 0.05
    # Frame-rate adequacy: flights with fewer samples cannot be segmented reliably.
    min_samples_per_flight: int = 8


@dataclass
class AttributionConfig:
    keypoint_min_score: float = 0.35
    max_gap_radii: float = 1.6  # beyond this the touch is "unknown"
    # Half-thickness of body parts in ball radii (ball radius ~0.11 m). These
    # are hand-tuned heuristics, not anthropometric measurements.
    half_thickness_radii: dict[str, float] = field(
        default_factory=lambda: {
            "foot": 0.35,
            "shin": 0.45,
            "thigh": 0.65,
            "head": 0.0,  # head is modelled as a disc with its own radius
            "chest": 0.0,
            "shoulder": 0.5,
            "arm": 0.4,  # forearm and upper arm (a contact here is a handball)
        }
    )
    ground_tol_radii: float = 0.6
    ground_below_feet_max_radii: float = 1.0
    foot_contact_gap_radii: float = 0.3  # a foot this close beats "ground"
    max_extrapolation_diameters: float = 1.5  # contact this far from any observed ball -> "unknown"
    ground_window_s: float = 0.5  # window for the standing-foot ground level
    wrong_side_penalty: float = 0.6  # gap penalty if the ball is below the part
    overlap_tiebreak: float = 0.1  # weight of centre-to-part distance between overlapping parts
    border_margin_radii: float = 1.0  # contact closer than this to the border: lower confidence
    head_radius_radii: float = 0.85  # head disc radius in ball radii (heuristic)
    # Planted foot: a foot or shin whose ankle moves slower than this around the
    # contact (ball diameters per second, over +-motion_window_s) while the
    # other ankle moves faster and is higher is the standing leg, which often overlaps the
    # ball in 2D without touching it. Its cost gets planted_penalty_radii.
    # Heuristics, checked against labelled sides (docs/EVALUATION.md).
    motion_window_s: float = 0.1
    planted_speed_diameters_per_s: float = 1.0
    planted_penalty_radii: float = 0.8
    planted_lower_radii: float = 0.3  # ... and its ankle is at least this much lower than the other ankle,
    planted_speed_ratio: float = 3.0  # ... or the other ankle moves at least this many times faster
    # Side (left/right) is reported only when it is supported by the image:
    # the hips must be separated by at least this fraction of the torso length
    # (otherwise the player is side-on), and the two legs' points nearest the
    # ball must be at least this many ball radii apart horizontally.
    profile_hip_frac: float = 0.15
    leg_separation_radii: float = 0.5
    # Stability: the other leg's best part must cost at least this much more
    # (ball radii) than the winner, else the side is not reported. Set from the
    # spread of this margin across re-encoded copies of the same clip (docs/EVALUATION.md).
    side_min_margin_radii: float = 0.2


@dataclass
class ScopeConfig:
    """What the counter is built for, and how stretches outside it are found
    (see scope.py). Heuristics chosen on the ten development clips."""

    enabled: bool = True
    # Carry: ball within this surface gap of a body part (ball radii) and
    # slower than this (ball diameters per real-time second) for at least
    # carry_min_s, and at least carry_apex_factor times the longest a ball in
    # free flight stays that slow (2 v / g).
    carry_gap_radii: float = 0.5
    carry_speed_diameters_per_s: float = 3.0
    carry_min_s: float = 0.3
    carry_apex_factor: float = 2.0
    carry_max_hole_s: float = 0.09
    # Contacts within this time of a carry's start or end are the touches
    # that stop or release the ball, and still count.
    carry_boundary_tol_s: float = 0.09
    # Posture: lowest confident in-frame ankle below the hip by less than
    # posture_min_leg_ratio torso lengths, or torso tilted more than
    # posture_max_tilt_deg, means not standing. Decided over a sliding window.
    posture_ankle_min_score: float = 0.5
    posture_edge_band_frac: float = 0.08
    posture_min_leg_ratio: float = 0.9
    posture_max_tilt_deg: float = 55.0
    posture_window_s: float = 1.0
    posture_min_decided_frac: float = 0.3
    posture_min_duration_s: float = 1.0
    posture_max_hole_s: float = 0.25
    # Frame rate: ball low points with this prominence (ball diameters).
    low_point_prominence_diameters: float = 0.3
    low_point_max_gap_s: float = 0.2
    # Moving ball explained neither by a flight, a stall nor a carry.
    unexplained_min_s: float = 0.3
    unexplained_max_hole_s: float = 0.09
    # Clip status: share of the clip out of scope or low confidence above
    # which the status is not 'ok'.
    status_partial_frac: float = 0.2
    status_out_frac: float = 0.5
    # More than one player or ball (scope.crowd_flags): another person at least
    # this fraction of the player's height, with the ball within this many of
    # its heights; or another confident ball moving between 3 diameters/s (the
    # carry speed) and this speed. Decided by a sliding-window majority.
    crowd_person_min_height_frac: float = 0.5
    crowd_person_near_heights: float = 0.5
    crowd_ball_max_speed_d_per_s: float = 60.0
    crowd_window_s: float = 1.0
    crowd_min_duration_s: float = 1.0


@dataclass
class OverlayConfig:
    trail_seconds: float = 0.4  # trail also resets at every contact
    touch_flash_seconds: float = 0.35  # contact marker and label fade-out time
    # Flight arc: 'causal' (fit of samples seen so far, dashed prediction),
    # 'past' (fitted path up to now only) or 'full' (whole hindsight fit,
    # future part dashed).
    arc_mode: str = "causal"
    # Skeleton plausibility (limbs are not drawn when a test fails).
    bone_window_s: float = 1.0  # window for the median bone length
    bone_jump_factor: float = 1.6  # bone longer than this x its recent median
    person_box_margin: float = 0.1  # keypoints outside the person box grown by this fraction
    edge_margin_frac: float = 0.02  # keypoints this close to the frame edge are treated as clamped
    # A leg drawn as a straight line (hip-knee-ankle within this angle) that
    # ends in this border band is the pose model extrapolating an unseen leg.
    leg_edge_band_frac: float = 0.08
    leg_collinear_deg: float = 12.0
    # Causal prediction: drawn once the flight's samples span this long, then
    # faded in over prediction_fade_in_s.
    prediction_min_span_s: float = 0.12
    prediction_fade_in_s: float = 0.1
    font_path: str = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
    font_bold_path: str = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
    crf: int = 18
    preset: str = "medium"


@dataclass
class PipelineConfig:
    models: ModelConfig = field(default_factory=ModelConfig)
    detection: DetectionConfig = field(default_factory=DetectionConfig)
    person: PersonConfig = field(default_factory=PersonConfig)
    tracking: TrackingConfig = field(default_factory=TrackingConfig)
    camera: CameraConfig = field(default_factory=CameraConfig)
    physics: PhysicsConfig = field(default_factory=PhysicsConfig)
    attribution: AttributionConfig = field(default_factory=AttributionConfig)
    scope: ScopeConfig = field(default_factory=ScopeConfig)
    overlay: OverlayConfig = field(default_factory=OverlayConfig)
    ball_registry: str = "configs/balls.yaml"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _update(obj: Any, values: dict[str, Any]) -> None:
    names = {f.name for f in fields(obj)}
    for key, value in values.items():
        if key not in names:
            raise KeyError(f"unknown config key '{key}' for {type(obj).__name__}")
        current = getattr(obj, key)
        if is_dataclass(current) and isinstance(value, dict):
            _update(current, value)
        else:
            setattr(obj, key, value)


PROFILES_FILE = "configs/profiles.yaml"
_REPO_ROOT = Path(__file__).resolve().parents[2]


def load_profiles(path: str | Path | None = None) -> dict[str, dict]:
    """Profiles file: ``profiles: {name: {section: {key: value}}}``. A
    relative path is tried against the working directory, then the repository."""
    p = Path(path or PROFILES_FILE)
    if not p.is_absolute() and not p.exists():
        p = _REPO_ROOT / p
    if not p.exists():
        return {}
    with open(p, encoding="utf-8") as fh:
        return (yaml.safe_load(fh) or {}).get("profiles", {}) or {}


def load_config(
    path: str | Path | None = None, profile: str | None = None, profiles_path: str | Path | None = None
) -> PipelineConfig:
    """Defaults, then the named profile (if any), then the YAML file at
    ``path``. Without ``profile`` the built-in defaults are used; they equal
    the ``accurate`` profile."""
    cfg = PipelineConfig()
    if profile is not None:
        profiles = load_profiles(profiles_path)
        if profile not in profiles:
            raise KeyError(f"unknown profile '{profile}'; known: {', '.join(sorted(profiles)) or 'none'}")
        _update(cfg, profiles[profile] or {})
        cfg.models.profile = profile
    if path is not None:
        with open(path, encoding="utf-8") as fh:
            data = yaml.safe_load(fh) or {}
        _update(cfg, data)
    return cfg
