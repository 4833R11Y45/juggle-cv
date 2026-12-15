"""Person pseudo-labels for the training images (teacher: COCO YOLOX-L ONNX).

Why: box2boxcam labels only the ball, and Open Images person boxes are not
exhaustive in every image. Training a 2-class detector on images with
unlabelled people would teach it that people are background. The teacher's
person boxes (score >= thr) are therefore added for training only; they are
never used as evaluation ground truth.

  python pseudo_persons.py --out ~/football_cv_data/pseudo_persons.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.yolox_onnx import YoloxOnnx  # noqa: E402

ROOT = Path.home() / "football_cv_data"
REPO = Path(__file__).resolve().parents[2]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=ROOT / "pseudo_persons.json")
    ap.add_argument("--thr", type=float, default=0.5)
    a = ap.parse_args()
    det = YoloxOnnx(str(REPO / "models/yolox_l.onnx"), {"person": 0, "ball": 32}, "cuda")
    files = sorted((ROOT / "openimages/images/train").glob("*.jpg"))
    files += sorted((ROOT / "raw/box2boxcam/images/train").glob("*.jpg"))
    res = json.loads(a.out.read_text()) if a.out.exists() else {}
    for i, f in enumerate(files):
        key = str(f.relative_to(ROOT))
        if key in res:
            continue
        img = cv2.imread(str(f))
        b, s = det(img, {"person": a.thr})["person"]
        res[key] = {"wh": [img.shape[1], img.shape[0]],
                    "person": [[round(float(v), 1) for v in bb] + [round(float(ss), 3)] for bb, ss in zip(b, s)]}
        if i % 500 == 0:
            print(i, len(files), flush=True)
            a.out.write_text(json.dumps(res))
    a.out.write_text(json.dumps(res))
    print("done", len(res))


if __name__ == "__main__":
    main()
