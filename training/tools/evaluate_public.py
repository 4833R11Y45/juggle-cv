"""Evaluate a YOLOX ONNX detector on the public datasets' own held-out splits.

  python evaluate_public.py --model PATH --classes person=0,ball=32 --name NAME

Lists (built by data/build_dataset.py, original labels only):
  oi_val, oi_test   Open Images V7 validation/test images containing a Football
                    (ball + person boxes from Open Images; persons are evaluated)
  b2b_val, b2b_test box2boxcam val (same match as train) and test (held-out match);
                    ball only, no person labels.
Full-frame pass, pipeline pre/post-processing, detections down to 0.001.
Writes results/public/<name>.json.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from common.metrics import ap_suite, iou  # noqa: E402
from common.yolox_onnx import YoloxOnnx  # noqa: E402

LISTS = Path.home() / "football_cv_data/yolox_ds/eval_public"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--classes", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    classes = {k: int(v) for k, v in (x.split("=") for x in a.classes.split(","))}
    det = YoloxOnnx(a.model, classes, a.device)
    out = {}
    for lst in ("oi_val", "oi_test", "b2b_val", "b2b_test"):
        items = json.loads((LISTS / f"{lst}.json").read_text())
        ball_imgs, pers_imgs = [], []
        hit = {0.15: 0, 0.30: 0}
        phit = n_b = n_p = 0
        for it in items:
            img = cv2.imread(it["path"])
            sx, sy = img.shape[1] / it["w"], img.shape[0] / it["h"]
            r = det(img, {"ball": 0.001, "person": 0.001})
            gb = np.array([[q[0] * sx, q[1] * sy, q[2] * sx, q[3] * sy] for q in it["ball"]]).reshape(-1, 4)
            bb, bs = r["ball"]
            ball_imgs.append((bb, bs, gb, []))
            if len(gb):
                ii = iou(gb, bb) if len(bb) else np.zeros((len(gb), 0))
                for t in hit:
                    hit[t] += int(((ii >= 0.5) & (bs[None, :] >= t)).any(1).sum()) if len(bb) else 0
                n_b += len(gb)
            if it["person"] is not None:
                gp = np.array([[q[0] * sx, q[1] * sy, q[2] * sx, q[3] * sy] for q in it["person"]]).reshape(-1, 4)
                pb, ps = r["person"]
                pers_imgs.append((pb, ps, gp, []))
                if len(gp):
                    ii = iou(gp, pb) if len(pb) else np.zeros((len(gp), 0))
                    phit += int(((ii >= 0.5) & (ps[None, :] >= 0.35)).any(1).sum()) if len(pb) else 0
                    n_p += len(gp)
        m = {"images": len(items), "ball_boxes": n_b}
        m.update({f"ball_{k}": v for k, v in ap_suite(ball_imgs).items()})
        m["ball_recall@0.15"] = hit[0.15] / max(n_b, 1)
        m["ball_recall@0.30"] = hit[0.30] / max(n_b, 1)
        if pers_imgs:
            m["person_boxes"] = n_p
            m.update({f"person_{k}": v for k, v in ap_suite(pers_imgs).items()})
            m["person_recall@0.35"] = phit / max(n_p, 1)
        out[lst] = m
        print(a.name, lst, {k: round(v, 4) if isinstance(v, float) else v for k, v in m.items()}, flush=True)
    od = HERE.parent / "results/public"
    od.mkdir(parents=True, exist_ok=True)
    (od / f"{a.name}.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
