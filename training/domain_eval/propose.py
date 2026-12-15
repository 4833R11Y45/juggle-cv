"""Step 1 of labelling the domain evaluation set: machine proposals.

Runs COCO YOLOX-L (the largest COCO model available, used only as a proposal
generator) at low thresholds on every frame, full frame plus a pipeline-style
ROI pass (crop around each of the top ball candidates, upsampled to 640).
Every proposal is then checked by an AI agent and corrected (see review tools); these
proposals are never used as labels without review.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.yolox_onnx import YoloxOnnx, nms  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=Path.home() / "football_cv_data/domain_eval")
    ap.add_argument("--model", default=str(ROOT / "models/yolox_l.onnx"))
    a = ap.parse_args()
    det = YoloxOnnx(a.model, {"person": 0, "ball": 32}, "cuda")
    index = json.loads((a.data / "frames_index.json").read_text())
    out = {}
    for k, it in enumerate(index):
        img = cv2.imread(str(a.data / "frames" / it["file"]))
        H, W = img.shape[:2]
        res = det(img, {"person": 0.2, "ball": 0.02})
        bb, bs = res["ball"]
        cands = [(b, s, "full") for b, s in zip(bb[:3], bs[:3])]
        roi = []
        for b, _, _ in cands:
            d = max(min(b[2] - b[0], b[3] - b[1]), 8)
            side = int(min(max(0.12 * min(H, W), 5 * d), H, W))
            cx, cy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
            x0 = int(np.clip(cx - side / 2, 0, W - side))
            y0 = int(np.clip(cy - side / 2, 0, H - side))
            r = det.detect_crop(img, x0, y0, side, {"ball": 0.02})["ball"]
            roi += [(rb, rs, "roi") for rb, rs in zip(r[0][:2], r[1][:2])]
        allc = cands + roi
        if allc:
            boxes = np.array([c[0] for c in allc])
            scores = np.array([c[1] for c in allc])
            keep = nms(boxes, scores, 0.5)
            allc = [allc[i] for i in keep]
        pb, ps = res["person"]
        out[it["file"]] = {
            "ball": [{"box": [round(float(v), 1) for v in b], "score": round(float(s), 3), "src": src}
                     for b, s, src in allc[:5]],
            "person": [{"box": [round(float(v), 1) for v in b], "score": round(float(s), 3)}
                       for b, s in zip(pb[:4], ps[:4])],
        }
        if k % 50 == 0:
            print(k, it["file"], len(allc))
    (a.data / "proposals.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
