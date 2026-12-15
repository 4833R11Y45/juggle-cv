"""Round-2 training-data additions (teacher: COCO YOLOX-L ONNX; training images only,
never the domain evaluation frames).

A. Truncated close-up person crops. For Open Images TRAIN persons at least 200 px
   tall, one crop per person (max 2 per image): crop height U(0.45, 0.9) x person
   height, aspect portrait 9:16 / square / landscape 16:9 at random, placed so the
   person is cut by the crop border (70 % keep the lower body, where the ball is).
   Persons in the crop are labelled by the teacher (score >= 0.5, run on the crop).
   Balls: Open Images ball boxes moved into crop coordinates; crops that cut a
   ball (10-90 % visible) are dropped.
B. Ball-box looseness check. For every Open Images TRAIN and box2boxcam TRAIN ball
   box, the teacher is run on a 5-diameter crop around it (the pipeline ROI pass);
   matched (IoU >= 0.5) boxes give the ratio label_diameter / teacher_diameter
   (diameter = min(w, h); balls within 2 % of an image border skipped). The
   teacher-refined box is stored for optional use.

Outputs (~/football_cv_data): closeups.json, ball_refine.json (+ summary printed).
"""

from __future__ import annotations

import json
import random
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.yolox_onnx import YoloxOnnx  # noqa: E402

ROOT = Path.home() / "football_cv_data"
REPO = Path(__file__).resolve().parents[2]


def iou(a, b):
    x1, y1, x2, y2 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    i = max(0, x2 - x1) * max(0, y2 - y1)
    return i / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i + 1e-9)


def main() -> None:
    rng = random.Random(7)
    det = YoloxOnnx(str(REPO / "models/yolox_l.onnx"), {"person": 0, "ball": 32}, "cuda")
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from build_dataset import b2b_items, oi_items
    pseudo = json.loads((ROOT / "pseudo_persons.json").read_text())
    oi = oi_items("train", pseudo)
    b2b = b2b_items("train", pseudo)
    closeups, refine, ratios = [], {}, {"oi": [], "b2b": []}
    for n_it, it in enumerate(oi + b2b):
        img = cv2.imread(str(it["path"]))
        H, W = img.shape[:2]
        sc = W / it["w"]
        key = str(it["path"].relative_to(ROOT))
        # B. ball looseness
        ref = []
        for b in it["ball"]:
            bb = [v * sc for v in b]
            d = min(bb[2] - bb[0], bb[3] - bb[1])
            tol = 0.02 * max(bb[2] - bb[0], bb[3] - bb[1])
            side = max(5 * d, 64)
            x0 = int(np.clip((bb[0] + bb[2]) / 2 - side / 2, 0, max(0, W - side)))
            y0 = int(np.clip((bb[1] + bb[3]) / 2 - side / 2, 0, max(0, H - side)))
            out = det.detect_crop(img, x0, y0, int(min(side, W, H)), {"ball": 0.1})
            boxes, scores = out["ball"]
            best = max(((iou(bb, q), q) for q in boxes), default=(0, None), key=lambda t: t[0])
            if best[0] >= 0.5:
                q = best[1]
                ref.append([float(v) / sc for v in q])
                edge = bb[0] <= tol or bb[1] <= tol or bb[2] >= W - tol or bb[3] >= H - tol
                if not edge and d >= 8:
                    ratios["oi" if it["src"].startswith("oi") else "b2b"].append(d / min(q[2] - q[0], q[3] - q[1]))
            else:
                ref.append(None)
        refine[key] = ref
        # A. close-up crops (Open Images only)
        if not it["src"].startswith("oi"):
            continue
        made = 0
        for p in sorted(it["person"], key=lambda q: -(q[3] - q[1])):
            if made >= 2:
                break
            pp = [v * sc for v in p]
            ph = pp[3] - pp[1]
            if ph < 200:
                break
            aspect = rng.choice([9 / 16, 1.0, 16 / 9])
            ch = rng.uniform(0.45, 0.9) * ph
            cw = ch * aspect
            if cw > W or ch > H:
                continue
            cx = (pp[0] + pp[2]) / 2 + rng.uniform(-0.25, 0.25) * cw
            cy = pp[3] - ch / 2 + rng.uniform(0, 0.1) * ch if rng.random() < 0.7 else pp[1] + ch / 2 - rng.uniform(0, 0.1) * ch
            x0 = float(np.clip(cx - cw / 2, 0, W - cw))
            y0 = float(np.clip(cy - ch / 2, 0, H - ch))
            balls, bad = [], False
            for b in it["ball"]:
                bb = [v * sc for v in b]
                c = [max(bb[0], x0), max(bb[1], y0), min(bb[2], x0 + cw), min(bb[3], y0 + ch)]
                vis = max(0, c[2] - c[0]) * max(0, c[3] - c[1]) / ((bb[2] - bb[0]) * (bb[3] - bb[1]) + 1e-9)
                if 0.1 < vis < 0.9:
                    bad = True
                elif vis >= 0.9:
                    balls.append([c[0] - x0, c[1] - y0, c[2] - x0, c[3] - y0])
            if bad:
                continue
            crop = img[int(y0):int(y0 + ch), int(x0):int(x0 + cw)]
            ps, ss = det(crop, {"person": 0.5})["person"]
            closeups.append({"src_key": key, "x0": int(x0), "y0": int(y0), "w": crop.shape[1], "h": crop.shape[0],
                             "person": [[float(v) for v in q] for q in ps], "ball": balls})
            made += 1
        if n_it % 500 == 0:
            print(n_it, len(closeups), flush=True)
    (ROOT / "closeups.json").write_text(json.dumps(closeups))
    (ROOT / "ball_refine.json").write_text(json.dumps(refine))
    summ = {"closeup_crops": len(closeups), "closeup_person_boxes": sum(len(c["person"]) for c in closeups),
            "closeup_ball_boxes": sum(len(c["ball"]) for c in closeups)}
    for k, v in ratios.items():
        v = np.array(v)
        summ[f"label_over_teacher_{k}"] = {"n": len(v), "median": round(float(np.median(v)), 4),
                                           "mean": round(float(v.mean()), 4), "p10": round(float(np.percentile(v, 10)), 4),
                                           "p90": round(float(np.percentile(v, 90)), 4)}
    (ROOT / "closeups_refine_summary.json").write_text(json.dumps(summ, indent=1))
    print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main()
