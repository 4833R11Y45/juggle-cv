"""Stage 1: per-frame inference (detection, ROI re-detection, tracking, pose,
camera motion). Results are cached to an ``.npz`` file so the physics and
overlay stages can be re-run without touching the models.

Everything here is streamed frame by frame; the per-frame outputs are small
fixed-size arrays, so memory grows by roughly 1.5 kB per frame regardless of
resolution.
"""

from __future__ import annotations

import logging
import time
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .cache import model_paths, person_classes
from .camera import CameraMotionEstimator
from .config import PipelineConfig
from .models.rtmpose import HALPE26_NAMES, RTMPose
from .models.yolox import YOLOX, Detections
from .person_track import PersonPropagator
from .tracking import BallCandidate, BallTracker
from .video_io import VideoInfo, probe, read_frames

log = logging.getLogger(__name__)

N_KP = len(HALPE26_NAMES)
CACHE_VERSION = 4  # 4: border-aware tracker gating


@dataclass
class FrameData:
    """Everything stage 1 produces, as dense arrays indexed by frame."""

    video: str
    width: int
    height: int
    nominal_fps: float
    time_base_num: int
    time_base_den: int
    t: np.ndarray  # (F,) seconds from the first frame's PTS
    pts: np.ndarray  # (F,) int, source PTS
    duplicate: np.ndarray  # (F,) bool: frame identical to the previous one
    ball: np.ndarray  # (F, 5) cx, cy, w, h, score of the associated detection; NaN if none
    ball_source: np.ndarray  # (F,) -1 none, 0 full-frame pass, 1 ROI pass, 2 tiled search
    raw_ball_any: np.ndarray  # (F,) bool: full-frame pass returned any sports-ball box
    n_persons: np.ndarray  # (F,) persons detected
    n_balls_confident: np.ndarray  # (F,) ball boxes with score >= acquire_score (all passes)
    cand: np.ndarray  # (C, 7) frame, cx, cy, w, h, score, source (all candidates)
    persons: np.ndarray  # (F, P, 5) x1, y1, x2, y2, score; NaN if absent
    kpts: np.ndarray  # (F, P, 26, 3) x, y, score; NaN if absent
    cam: np.ndarray  # (F, 3, 3) map current frame -> frame 0 pixels
    cam_inliers: np.ndarray  # (F,) feature inliers of the camera-motion fit
    timings_ms: dict[str, float] = field(default_factory=dict)
    providers: list[str] = field(default_factory=list)
    info: dict = field(default_factory=dict)
    key: dict = field(default_factory=dict)  # see cache.inference_key

    _ARRAYS = (
        "t", "pts", "duplicate", "ball", "ball_source", "raw_ball_any", "n_persons",
        "n_balls_confident", "cand", "persons", "kpts", "cam", "cam_inliers",
    )  # fmt: skip

    def save(self, path: str | Path) -> None:
        import json

        meta = {
            "version": CACHE_VERSION, "video": self.video, "width": self.width, "height": self.height,
            "nominal_fps": self.nominal_fps, "time_base": [self.time_base_num, self.time_base_den],
            "timings_ms": self.timings_ms, "providers": self.providers, "info": self.info, "key": self.key,
        }  # fmt: skip
        np.savez_compressed(path, meta=np.array(json.dumps(meta)), **{k: getattr(self, k) for k in self._ARRAYS})

    @classmethod
    def load(cls, path: str | Path) -> FrameData:
        import json

        z = np.load(path, allow_pickle=False)
        meta = json.loads(str(z["meta"]))
        if meta.get("version") != CACHE_VERSION:
            raise ValueError(f"cache {path} has version {meta.get('version')}, expected {CACHE_VERSION}")
        return cls(
            video=meta["video"], width=meta["width"], height=meta["height"], nominal_fps=meta["nominal_fps"],
            time_base_num=meta["time_base"][0], time_base_den=meta["time_base"][1],
            timings_ms=meta["timings_ms"], providers=meta["providers"], info=meta["info"], key=meta.get("key", {}),
            **{k: z[k] for k in cls._ARRAYS},
        )  # fmt: skip

    @property
    def num_frames(self) -> int:
        return len(self.t)


def _candidates(dets: Detections, source: int, offset=(0.0, 0.0)) -> list[BallCandidate]:
    return [
        BallCandidate(
            cx=float((x1 + x2) / 2 + offset[0]),
            cy=float((y1 + y2) / 2 + offset[1]),
            w=float(x2 - x1),
            h=float(y2 - y1),
            score=float(s),
            source=source,
        )  # fmt: skip
        for (x1, y1, x2, y2), s in zip(dets.boxes, dets.scores)
    ]


def _dist_to_box(x: float, y: float, box: np.ndarray) -> float:
    dx = max(box[0] - x, 0.0, x - box[2])
    dy = max(box[1] - y, 0.0, y - box[3])
    return float(np.hypot(dx, dy))


def _tiles(w: int, h: int, side: int, overlap: float = 0.2) -> list[tuple[int, int, int]]:
    """Overlapping square tiles (x0, y0, side) covering a w x h frame."""
    side = int(min(side, w, h))
    step = max(1, int(side * (1 - overlap)))
    xs = list(range(0, max(w - side, 0) + 1, step))
    ys = list(range(0, max(h - side, 0) + 1, step))
    if xs[-1] != w - side:
        xs.append(w - side)
    if ys[-1] != h - side:
        ys.append(h - side)
    return [(x, y, side) for y in ys for x in xs]


def _nms_candidates(cands: list[BallCandidate], iou: float = 0.5) -> list[BallCandidate]:
    from .models.yolox import nms

    if not cands:
        return []
    boxes = np.array([[c.cx - c.w / 2, c.cy - c.h / 2, c.cx + c.w / 2, c.cy + c.h / 2] for c in cands])
    keep = nms(boxes, np.array([c.score for c in cands]), iou)
    return [cands[i] for i in keep]


class InferenceEngine:
    def __init__(self, cfg: PipelineConfig) -> None:
        self.cfg = cfg
        paths = model_paths(cfg)
        mc = cfg.models
        self.detector = YOLOX(str(paths["detector"]), mc.device, mc.threads)
        self.pose = RTMPose(str(paths["pose"]), mc.device, mc.threads)
        # Class indices come from the profile / model card, not from code.
        self.cls_person = int(mc.detector_classes["person"])
        self.cls_ball = int(mc.detector_classes["ball"])
        # Optional separate person detector (e.g. a pretrained COCO model while
        # the ball comes from a football-specific one).
        self.person_detector = (
            YOLOX(str(paths["person_detector"]), mc.device, mc.threads) if "person_detector" in paths else None
        )
        self.cls_person_pd = int(person_classes(cfg)["person"])

    @property
    def providers(self) -> list[str]:
        return [self.detector.session.get_providers()[0], self.pose.session.get_providers()[0]]

    def _detect_persons(self, img: np.ndarray) -> Detections:
        dc = self.cfg.detection
        return self.person_detector(img, {self.cls_person_pd: dc.person_score}, dc.nms_iou).of_class(self.cls_person_pd)

    def _detect_crop(self, image: np.ndarray, x0: int, y0: int, side: int, source: int) -> list[BallCandidate]:
        crop = image[y0 : y0 + side, x0 : x0 + side]
        dets = self.detector(crop, {self.cls_ball: self.cfg.detection.roi_ball_score}, self.cfg.detection.nms_iou)
        return _candidates(dets, source, (x0, y0))

    def _roi_detect(self, image: np.ndarray, center: np.ndarray, diameter: float) -> list[BallCandidate]:
        dc = self.cfg.detection
        h, w = image.shape[:2]
        side = max(dc.roi_min_frac * min(h, w), dc.roi_size_in_diameters * diameter)
        side = int(min(side, h, w))
        x0 = int(np.clip(center[0] - side / 2, 0, w - side))
        y0 = int(np.clip(center[1] - side / 2, 0, h - side))
        return self._detect_crop(image, x0, y0, side, 1)

    def _tiled_search(self, image: np.ndarray) -> list[BallCandidate]:
        h, w = image.shape[:2]
        side = int(self.cfg.detection.tile_scale * self.detector.input_hw[0])
        if side >= max(h, w):
            return []  # the full-frame pass already sees the image at this scale
        out: list[BallCandidate] = []
        for x0, y0, s in _tiles(w, h, side):
            out += self._detect_crop(image, x0, y0, s, 2)
        return _nms_candidates(out)

    def run(
        self,
        video_path: str | Path,
        info: VideoInfo | None = None,
        max_frames: int | None = None,
        progress: bool = True,
    ) -> FrameData:
        cfg = self.cfg
        dc = cfg.detection
        info = info or probe(video_path)
        tracker = BallTracker(cfg.tracking)
        camera = CameraMotionEstimator(cfg.camera)
        P = dc.max_persons_for_pose
        cols: dict[str, list] = defaultdict(list)
        cands: list[list[float]] = []
        timing: dict[str, float] = defaultdict(float)
        n = 0
        last_tiled_t = -np.inf
        input_side = max(self.detector.input_hw)
        bar = None
        if progress:
            from tqdm import tqdm

            total = info.num_frames if max_frames is None else min(max_frames, info.num_frames)
            bar = tqdm(total=total, desc=Path(video_path).name[:40], unit="f")
        prev: dict | None = None
        split = self.person_detector is not None
        prop = PersonPropagator(cfg.person, (info.width, info.height)) if cfg.person.propagate else None
        if split and prop is None:
            raise ValueError("a separate person detector needs person.propagate (or it would run every frame)")
        person_calls: list[int] = []
        last_boxes, last_n, n_persons, propagated = np.zeros((0, 4), np.float32), 0, 0, False
        t_dec = time.perf_counter()
        for fr in read_frames(video_path, max_frames, info):
            timing["decode"] += time.perf_counter() - t_dec
            img = fr.image
            H, W = img.shape[:2]
            tracker.frame_wh, tracker.border_frac = (W, H), dc.border_touch_frac
            n += 1
            if fr.duplicate and prev is not None:
                # Conformed footage repeats frames: the repeat carries no new
                # information and a stale timestamp, so reuse the results and
                # flag it (the physics stage drops duplicated samples).
                rec = dict(prev)
                rec["cam"] = camera.repeat()
                cols_append(cols, rec, fr, True)
                if bar is not None:
                    bar.update(1)
                t_dec = time.perf_counter()
                continue

            # 1. Full-frame detection (person + sports ball). With a separate
            # person detector the main one looks for the ball only, and the
            # person detector runs in step 3 when propagation needs it.
            t0 = time.perf_counter()
            if split:
                dets = self.detector(img, {self.cls_ball: dc.ball_score}, dc.nms_iou)
            else:
                dets = self.detector(img, {self.cls_person: dc.person_score, self.cls_ball: dc.ball_score}, dc.nms_iou)
            timing["detect"] += time.perf_counter() - t0
            if prop is not None and prop.wh != (W, H):
                prop = PersonPropagator(cfg.person, (W, H))
            pdets = None
            if not split:
                pdets = dets.of_class(self.cls_person)
            elif prop is None or prop.due(fr.t):
                t0 = time.perf_counter()
                pdets = self._detect_persons(img)
                timing["person_detect"] += time.perf_counter() - t0
            # Boxes known before pose: this frame's detections, or for the
            # ball re-acquisition gate the last propagated boxes.
            if pdets is not None and (prop is None or prop.due(fr.t)):
                gate_boxes = pdets.boxes
            elif prop is not None and prop.boxes is not None:
                gate_boxes = prop.boxes[np.isfinite(prop.boxes[:, 0])]
            else:
                gate_boxes = pdets.boxes if pdets is not None else np.zeros((0, 4), np.float32)
            full = _candidates(dets.of_class(self.cls_ball), 0)
            all_c = list(full)

            # 2. Association. The ROI pass runs when the full frame misses, or
            # always when the ball is too small for the full-frame input.
            chosen: BallCandidate | None = None
            if tracker.active:
                pool = [c for c in full if tracker.score_candidate(fr.t, c) is not None]
                small = tracker.diameter * input_side / max(W, H) < dc.small_ball_input_px
                if dc.roi_enabled and (not pool or small):
                    t0 = time.perf_counter()
                    pred, diam = tracker.prediction(fr.t)
                    roi = self._roi_detect(img, pred, diam)
                    timing["roi_detect"] += time.perf_counter() - t0
                    all_c += roi
                    pool += [c for c in roi if tracker.score_candidate(fr.t, c) is not None]
                if pool:
                    chosen = min(pool, key=lambda c: tracker.score_candidate(fr.t, c))
            else:
                good = [c for c in full if c.score >= dc.acquire_score]
                if not good and fr.t - last_tiled_t >= dc.tiled_search_interval_s:
                    t0 = time.perf_counter()
                    tiled = self._tiled_search(img)
                    timing["tiled_search"] += time.perf_counter() - t0
                    last_tiled_t = fr.t
                    all_c += tiled
                    good = [c for c in tiled if c.score >= dc.acquire_score]
                if good and len(gate_boxes):
                    good = [
                        c for c in good
                        if min(_dist_to_box(c.cx, c.cy, b) / max(b[3] - b[1], 1) for b in gate_boxes)
                        <= cfg.tracking.reacquire_max_dist_person_heights
                    ]  # fmt: skip
                if good:
                    chosen = max(good, key=lambda c: c.score)
            tracker.update(fr.t, chosen)
            for c in all_c:
                cands.append([fr.index, c.cx, c.cy, c.w, c.h, c.score, c.source])

            # 3. Pose on the person(s) nearest the ball.
            t0 = time.perf_counter()
            pb = np.full((P, 5), np.nan, np.float32)
            kp = np.full((P, N_KP, 3), np.nan, np.float32)
            mask_boxes = pdets.boxes if pdets is not None else np.zeros((0, 4), np.float32)
            if prop is not None:
                propagated = False
                if not prop.due(fr.t):
                    sl = np.flatnonzero(np.isfinite(prop.boxes[:, 0]))
                    kp_p = np.full((P, N_KP, 3), np.nan, np.float32)
                    kp_p[sl] = self.pose(img, prop.boxes[sl].astype(np.float32))
                    if prop.pose_ok(kp_p[0]):
                        propagated = True
                        kp = kp_p
                        pb[sl, :4] = prop.boxes[sl]
                        pb[sl, 4] = prop.scores[sl]
                        # Camera mask: the propagated boxes plus the people seen
                        # at the last detection (bystanders move too).
                        mask_boxes = np.concatenate([pb[sl, :4], last_boxes]).astype(np.float32)
                        n_persons = last_n
                if not propagated:
                    # Start, interval, or the propagated pose collapsed. A
                    # combined detector already returned this frame's people.
                    if pdets is None:
                        t1 = time.perf_counter()
                        pdets = self._detect_persons(img)
                        dt = time.perf_counter() - t1
                        timing["person_detect"] += dt
                        t0 += dt  # keep it out of the pose time
                    person_calls.append(fr.index)
                    prop.detected(fr.t)
                    mask_boxes = pdets.boxes
                    last_boxes, last_n = pdets.boxes, len(pdets.boxes)
                    n_persons = last_n
            if (prop is None or not propagated) and len(pdets.boxes):
                ref = None
                if chosen is not None:
                    ref = (chosen.cx, chosen.cy)
                elif tracker.active:
                    ref = tuple(tracker.prediction(fr.t)[0])
                if ref is not None:
                    order = np.argsort([_dist_to_box(ref[0], ref[1], b) for b in pdets.boxes])
                else:
                    areas = (pdets.boxes[:, 2] - pdets.boxes[:, 0]) * (pdets.boxes[:, 3] - pdets.boxes[:, 1])
                    order = np.argsort(-areas)
                sel = order[:P]
                pb[: len(sel), :4] = pdets.boxes[sel]
                pb[: len(sel), 4] = pdets.scores[sel]
                kp[: len(sel)] = self.pose(img, pdets.boxes[sel])
            if prop is not None:
                prop.update(kp, pb[:, :4].astype(np.float64), pb[:, 4])
            timing["pose"] += time.perf_counter() - t0

            # 4. Camera motion, masking everything that moves on its own.
            t0 = time.perf_counter()
            balls_xyxy = []
            if chosen is not None:
                r = chosen.diameter / 2
                balls_xyxy.append([chosen.cx - r, chosen.cy - r, chosen.cx + r, chosen.cy + r])
            cam = camera.update(img, mask_boxes, np.asarray(balls_xyxy, np.float32).reshape(-1, 4))
            timing["camera"] += time.perf_counter() - t0

            confident = _nms_candidates([c for c in all_c if c.score >= dc.acquire_score])
            rec = {
                "ball": [chosen.cx, chosen.cy, chosen.w, chosen.h, chosen.score] if chosen else [np.nan] * 5,
                "ball_source": chosen.source if chosen else -1,
                "raw_ball_any": len(full) > 0,
                "n_persons": n_persons if prop is not None else len(pdets.boxes),
                "n_balls_confident": len(confident),
                "persons": pb,
                "kpts": kp,
                "cam": cam,
                "cam_inliers": camera.inliers[-1],
            }
            cols_append(cols, rec, fr, False)
            prev = rec
            if bar is not None:
                bar.update(1)
            t_dec = time.perf_counter()
        if bar is not None:
            bar.close()
        n_inf = max(n - int(np.sum(cols["duplicate"])), 1)
        timings_ms = {k: 1000.0 * v / (n if k == "decode" else n_inf) for k, v in timing.items()}
        timings_ms["frames"] = n
        timings_ms["frames_inferred"] = n_inf
        if prop is not None:
            timings_ms["person_detect_calls"] = len(person_calls)
            timings_ms["person_detect_frames"] = person_calls
        return FrameData(
            video=str(video_path), width=info.width, height=info.height, nominal_fps=info.nominal_fps,
            time_base_num=info.time_base.numerator, time_base_den=info.time_base.denominator,
            t=np.asarray(cols["t"]), pts=np.asarray(cols["pts"], np.int64),
            duplicate=np.asarray(cols["duplicate"], bool),
            ball=np.asarray(cols["ball"], np.float32).reshape(-1, 5),
            ball_source=np.asarray(cols["ball_source"], np.int8),
            raw_ball_any=np.asarray(cols["raw_ball_any"], bool),
            n_persons=np.asarray(cols["n_persons"], np.int16),
            n_balls_confident=np.asarray(cols["n_balls_confident"], np.int16),
            cand=np.asarray(cands, np.float32).reshape(-1, 7),
            persons=np.asarray(cols["persons"], np.float32).reshape(-1, P, 5),
            kpts=np.asarray(cols["kpts"], np.float32).reshape(-1, P, N_KP, 3),
            cam=np.asarray(cols["cam"]).reshape(-1, 3, 3),
            cam_inliers=np.asarray(cols["cam_inliers"], np.int32),
            timings_ms=timings_ms, providers=self.providers, info=info.to_dict(),
        )  # fmt: skip


def cols_append(cols: dict[str, list], rec: dict, fr, dup: bool) -> None:
    for k, v in rec.items():
        cols[k].append(v)
    cols["t"].append(fr.t)
    cols["pts"].append(fr.pts)
    cols["duplicate"].append(dup)
