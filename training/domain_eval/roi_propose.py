"""Proposals for balls the full-frame pass missed: the AI labeller gives an approximate
centre and size (read off a grid view); YOLOX-L is run on a crop of 3x that
size around it (upsampled to 640, like the pipeline's ROI pass) at a very low
threshold, and the best box near the given point is returned. The result is
then checked by eye on a zoomed crop like every other label.

  python roi_propose.py "289:1340,330,350;295:1265,270,360" out.json
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.yolox_onnx import YoloxOnnx  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
DATA = Path.home() / "football_cv_data/domain_eval"


def main() -> None:
    specs, out = sys.argv[1], Path(sys.argv[2])
    det = YoloxOnnx(str(ROOT / "models/yolox_l.onnx"), {"person": 0, "ball": 32}, "cuda")
    index = json.loads((DATA / "frames_index.json").read_text())
    res = json.loads(out.read_text()) if out.exists() else {}
    for spec in specs.split(";"):
        i, v = spec.split(":")
        cx, cy, s = [float(x) for x in v.split(",")]
        img = cv2.imread(str(DATA / "frames" / index[int(i)]["file"]))
        H, W = img.shape[:2]
        best = None
        for mult in (3.0, 2.0, 5.0):
            side = int(min(max(mult * s, 64), H, W))
            x0 = int(np.clip(cx - side / 2, 0, W - side))
            y0 = int(np.clip(cy - side / 2, 0, H - side))
            b, sc = det.detect_crop(img, x0, y0, side, {"ball": 0.003})["ball"]
            for bb, ss in zip(b, sc):
                c = ((bb[0] + bb[2]) / 2, (bb[1] + bb[3]) / 2)
                if np.hypot(c[0] - cx, c[1] - cy) < 0.8 * s and (best is None or ss > best[1]):
                    best = (bb, ss, mult)
        res[i] = None if best is None else {"box": [round(float(x), 1) for x in best[0]],
                                            "score": round(float(best[1]), 4), "mult": best[2]}
        print(i, res[i])
    out.write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
