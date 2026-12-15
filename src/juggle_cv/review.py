"""Touch review sheet: one crop per detected touch, for manual checking.

Each tile shows the frame nearest to the estimated contact time, cropped
around the contact, with:

* the skeleton of that frame (keypoints below the attribution threshold are
  not drawn, as they are not used),
* a thin yellow ring: the ball as detected in that frame,
* a thick ring in the label colour: the ball at the estimated contact time,
  from the fitted arcs. It is offset from the yellow ring when the contact
  falls between frames or the ball is moving fast.

Tiles are separated by a grey border so neighbouring crops cannot be mistaken
for one image. This is how the labels in docs/EVALUATION.md were checked by hand.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from .analysis import AnalysisResult, ball_circles
from .config import PipelineConfig
from .inference import FrameData
from .models.rtmpose import KP
from .overlay import BALL_C, PART_COLOURS, SKELETON, pretty
from .video_io import read_frames

TILE_BORDER = (90, 90, 90)


def review_sheet(
    fd: FrameData, res: AnalysisResult, out_path: str | Path, cfg: PipelineConfig, tile: int = 320, cols: int = 6
) -> None:
    thr = cfg.attribution.keypoint_min_score
    circles = ball_circles(fd, cfg.detection.border_touch_frac)
    wanted: dict[int, list[int]] = {}
    for i, tch in enumerate(res.touches):
        f = int(np.argmin(np.abs(fd.t - tch.t)))
        wanted.setdefault(f, []).append(i)
    tiles: dict[int, np.ndarray] = {}
    for fr in read_frames(fd.video, max(wanted) + 1 if wanted else 0):
        if fr.index not in wanted:
            continue
        for i in wanted[fr.index]:
            tch = res.touches[i]
            img = fr.image.copy()
            kp = fd.kpts[fr.index, 0]
            for a, b in SKELETON:
                pa, pb = kp[KP[a]], kp[KP[b]]
                if pa[2] >= thr and pb[2] >= thr:
                    col = (
                        (255, 200, 60)
                        if a.startswith("left")
                        else (40, 150, 255)
                        if a.startswith("right")
                        else (235, 235, 235)
                    )
                    cv2.line(img, (int(pa[0]), int(pa[1])), (int(pb[0]), int(pb[1])), col, 3, cv2.LINE_AA)
            bx, by, bd = circles[fr.index]
            if not np.isnan(bx):
                cv2.circle(img, (int(bx), int(by)), int(bd / 2), BALL_C, 1, cv2.LINE_AA)
            col = PART_COLOURS.get(tch.body_part, (255, 255, 255))
            c = (int(tch.x_img), int(tch.y_img))
            cv2.circle(img, c, int(tch.r_img), col, 3, cv2.LINE_AA)
            half = int(max(4 * tch.r_img, 0.18 * max(fd.width, fd.height)))
            x0, y0 = c[0] - half, c[1] - half
            pad = cv2.copyMakeBorder(img, half, half, half, half, cv2.BORDER_CONSTANT)
            crop = pad[y0 + half : y0 + 3 * half, x0 + half : x0 + 3 * half]
            crop = cv2.resize(crop, (tile, tile))
            crop = cv2.copyMakeBorder(crop, 3, 3, 3, 3, cv2.BORDER_CONSTANT, value=TILE_BORDER)
            lab = f"#{i + 1} f{tch.frame_float:.1f} {pretty(tch.body_part)} {tch.confidence:.2f}"
            cv2.rectangle(crop, (3, 3), (tile + 3, 25), (0, 0, 0), -1)
            cv2.putText(crop, lab, (7, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.45, col, 1, cv2.LINE_AA)
            tiles[i] = crop
    ordered = [tiles[i] for i in sorted(tiles)]
    if not ordered:
        return
    while len(ordered) % cols:
        ordered.append(np.zeros_like(ordered[0]))
    rows = [np.hstack(ordered[i : i + cols]) for i in range(0, len(ordered), cols)]
    cv2.imwrite(str(out_path), np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 85])
