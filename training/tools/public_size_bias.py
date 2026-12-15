"""Ball-diameter bias on NON-evaluation labelled data (Open Images val + test,
box2boxcam val), for deciding whether a diameter correction factor is justified.

For each labelled ball (min side >= 12 px, not within 2 % of a border), the
detector runs on the pipeline-style ROI crop (5 diameters, square) and the
best-IoU ball (IoU >= 0.5) gives predicted/label diameter (min(w, h)).
Nothing here is fitted on the domain evaluation frames.

  python public_size_bias.py --model X.onnx --classes person=0,ball=1 --name NAME
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.yolox_onnx import YoloxOnnx  # noqa: E402

DS = Path.home() / "football_cv_data/yolox_ds/eval_public"


def iou(a, b):
    x1, y1, x2, y2 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    i = max(0, x2 - x1) * max(0, y2 - y1)
    return i / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i + 1e-9)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--classes", required=True)
    ap.add_argument("--name", required=True)
    a = ap.parse_args()
    cls = {k: int(v) for k, v in (x.split("=") for x in a.classes.split(","))}
    det = YoloxOnnx(a.model, cls, "cuda")
    res = {}
    for split in ("oi_val", "oi_test", "b2b_val"):
        r = []
        for it in json.loads((DS / f"{split}.json").read_text()):
            img = None
            for b in it["ball"]:
                if img is None:
                    img = cv2.imread(it["path"])
                    sc = img.shape[1] / it["w"]
                H, W = img.shape[:2]
                bb = [v * sc for v in b]
                d = min(bb[2] - bb[0], bb[3] - bb[1])
                tol = 0.02 * max(bb[2] - bb[0], bb[3] - bb[1])
                if d < 12 or bb[0] <= tol or bb[1] <= tol or bb[2] >= W - tol or bb[3] >= H - tol:
                    continue
                side = int(min(max(5 * d, 64), W, H))
                x0 = int(np.clip((bb[0] + bb[2]) / 2 - side / 2, 0, W - side))
                y0 = int(np.clip((bb[1] + bb[3]) / 2 - side / 2, 0, H - side))
                boxes, _ = det.detect_crop(img, x0, y0, side, {"ball": 0.1})["ball"]
                best = max(((iou(bb, q), q) for q in boxes), default=(0, None), key=lambda t: t[0])
                if best[0] >= 0.5:
                    q = best[1]
                    r.append(min(q[2] - q[0], q[3] - q[1]) / d)
        v = np.array(r)
        res[split] = {"n": len(v), "median": round(float(np.median(v)), 4), "mean": round(float(v.mean()), 4),
                      "std": round(float(v.std()), 4)} if len(v) else {"n": 0}
    out = Path(__file__).resolve().parents[1] / "results/public" / f"{a.name}_size_bias.json"
    out.write_text(json.dumps(res, indent=1))
    print(a.name, json.dumps(res))


if __name__ == "__main__":
    main()
