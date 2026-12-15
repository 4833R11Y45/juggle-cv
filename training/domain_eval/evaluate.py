"""Evaluate a YOLOX ONNX detector on the hand-checked domain evaluation set.

  python evaluate.py --model PATH --classes person=0,ball=32 --name coco_yolox_m [--device cuda]

Two passes per frame, both with the pipeline's pre/post-processing:
  full : whole frame letterboxed to the model input (pipeline step 1);
  roi  : "oracle" ROI pass, the pipeline's step-2 crop (side = max(0.12*min(H,W),
         5*diameter), clipped inside the image) centred on the LABELLED ball,
         i.e. the detector's accuracy when the tracker prediction is right.
Detections are kept down to score 0.001 for AP and cached in
results/domain/<name>_dets.json; metrics go to results/domain/<name>_metrics.json.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from common.metrics import ap_suite, ball_diameter, iou  # noqa: E402
from common.yolox_onnx import YoloxOnnx  # noqa: E402

DATA = Path.home() / "football_cv_data/domain_eval"
OUT = HERE.parent / "results/domain"
BALL_THR, ACQ_THR, ROI_THR, PERSON_THR = 0.15, 0.30, 0.10, 0.35


def run(model, classes, device, labels):
    det = YoloxOnnx(model, classes, device)
    res = {}
    for r in labels:
        img = cv2.imread(str(DATA / "frames" / r["file"]))
        H, W = img.shape[:2]
        full = det(img, {"ball": 0.001, "person": 0.05})
        rec = {"ball": [[*map(float, b), float(s)] for b, s in zip(*full["ball"])][:100],
               "person": [[*map(float, b), float(s)] for b, s in zip(*full["person"])][:20]}
        if r["ball"] is not None and r.get("diam_label"):
            b = r["ball"]
            cx, cy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
            side = int(min(max(0.12 * min(H, W), 5 * r["diam_label"]), H, W))
            x0 = int(np.clip(cx - side / 2, 0, W - side))
            y0 = int(np.clip(cy - side / 2, 0, H - side))
            roi = det.detect_crop(img, x0, y0, side, {"ball": 0.001})["ball"]
            rec["roi"] = [[*map(float, bb), float(s)] for bb, s in zip(*roi)][:50]
        res[str(r["id"])] = rec
    return res


def subsets(r):
    yield "all"
    yield "group:" + r["group"]
    yield "clip:" + r["clip"].replace("mixkit-", "")[:40]
    if r["ball"] is None:
        yield "cond:no_ball"
        return
    for c in ("blurred", "occluded", "edge", "small"):
        if r.get(c):
            yield "cond:" + c
    if not any(r.get(c) for c in ("blurred", "occluded", "edge", "small")):
        yield "cond:clean"


def metrics(labels, dets):
    groups = defaultdict(list)
    for r in labels:
        for g in subsets(r):
            groups[g].append(r)
    out = {}
    for g, rs in groups.items():
        imgs_full, imgs_roi = [], []
        n_ball = hit15 = hit30 = roi_hit = 0
        fp30_noball = n_noball = 0
        size_err, size_err_roi = [], []
        p_hit = p_n = 0
        p_ious = []
        for r in rs:
            d = dets[str(r["id"])]
            gt = [r["ball"]] if r["ball"] is not None else []
            ign = r["ignore"]
            fb = np.array([x[:4] for x in d["ball"]]).reshape(-1, 4)
            fs = np.array([x[4] for x in d["ball"]])
            imgs_full.append((fb, fs, gt, ign))
            if gt:
                n_ball += 1
                ious = iou(fb, np.array(gt))[:, 0] if len(fb) else np.zeros(0)
                hit15 += bool(((ious >= 0.5) & (fs >= BALL_THR)).any())
                hit30 += bool(((ious >= 0.5) & (fs >= ACQ_THR)).any())
                ok = (ious >= 0.5) & (fs >= BALL_THR)
                if ok.any() and r.get("diam_label") and not r.get("occluded"):
                    k = int(np.argmax(np.where(ok, fs, -1)))
                    dp = ball_diameter(fb[k], r["width"], r["height"])
                    if dp:
                        size_err.append((dp / r["diam_label"] - 1, r.get("blurred", False)))
                if "roi" in d:
                    rb = np.array([x[:4] for x in d["roi"]]).reshape(-1, 4)
                    rsc = np.array([x[4] for x in d["roi"]])
                    imgs_roi.append((rb, rsc, gt, ign))
                    ri = iou(rb, np.array(gt))[:, 0] if len(rb) else np.zeros(0)
                    okr = (ri >= 0.5) & (rsc >= ROI_THR)
                    roi_hit += bool(okr.any())
                    if okr.any() and not r.get("occluded"):
                        k = int(np.argmax(np.where(okr, rsc, -1)))
                        dp = ball_diameter(rb[k], r["width"], r["height"])
                        if dp:
                            size_err_roi.append((dp / r["diam_label"] - 1, r.get("blurred", False)))
            else:
                n_noball += 1
                if len(fb):
                    keep = fs >= ACQ_THR
                    if ign and keep.any():
                        from common.metrics import ioa
                        keep &= ~(ioa(fb, np.array(ign)).max(1) >= 0.5)
                    fp30_noball += bool(keep.any())
            if r["person"] is not None:
                p_n += 1
                pb = np.array([x[:4] for x in d["person"] if x[4] >= PERSON_THR]).reshape(-1, 4)
                pi = iou(pb, np.array([r["person"]]))[:, 0] if len(pb) else np.zeros(1)
                p_ious.append(float(pi.max()))
                p_hit += bool(pi.max() >= 0.5)

        def stats(v):
            if not v:
                return None
            a = np.array(v)
            return {"n": len(a), "mean": float(a.mean()), "median": float(np.median(a)), "std": float(a.std()),
                    "p10": float(np.percentile(a, 10)), "p90": float(np.percentile(a, 90))}

        m = {"frames": len(rs), "balls": n_ball}
        if n_ball:
            m.update({f"full_{k}": v for k, v in ap_suite(imgs_full).items()})
            m["full_recall@0.15"] = hit15 / n_ball
            m["full_recall@0.30"] = hit30 / n_ball
            if imgs_roi:
                m.update({f"roi_{k}": v for k, v in ap_suite(imgs_roi).items()})
                m["roi_recall@0.10"] = roi_hit / len(imgs_roi)
            m["size_err_full"] = stats([e for e, _ in size_err])
            m["size_err_full_blurred"] = stats([e for e, b in size_err if b])
            m["size_err_full_sharp"] = stats([e for e, b in size_err if not b])
            m["size_err_roi"] = stats([e for e, _ in size_err_roi])
            m["size_err_roi_blurred"] = stats([e for e, b in size_err_roi if b])
            m["size_err_roi_sharp"] = stats([e for e, b in size_err_roi if not b])
        if n_noball:
            m["noball_frames"] = n_noball
            m["noball_false_alarm_rate@0.30"] = fp30_noball / n_noball
        if p_n:
            m["person_recall@0.35_iou0.5"] = p_hit / p_n
            m["person_mean_best_iou"] = float(np.mean(p_ious))
        out[g] = m
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--classes", required=True, help="person=0,ball=32")
    ap.add_argument("--name", required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--reuse", action="store_true")
    a = ap.parse_args()
    classes = {k: int(v) for k, v in (x.split("=") for x in a.classes.split(","))}
    labels = json.loads((HERE / "domain_eval_labels.json").read_text())["frames"]
    OUT.mkdir(parents=True, exist_ok=True)
    dp = OUT / f"{a.name}_dets.json"
    if a.reuse and dp.exists():
        dets = json.loads(dp.read_text())
    else:
        dets = run(a.model, classes, a.device, labels)
        dp.write_text(json.dumps(dets))
    m = metrics(labels, dets)
    (OUT / f"{a.name}_metrics.json").write_text(json.dumps(m, indent=1))
    al = m["all"]
    print(a.name, {k: (round(v, 4) if isinstance(v, float) else v) for k, v in al.items() if not k.startswith("size")})
    print("size_err_full", al.get("size_err_full"), "\nsize_err_roi", al.get("size_err_roi"))


if __name__ == "__main__":
    main()
