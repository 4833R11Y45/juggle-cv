"""Downstream effect of the detector's person box on pose.

For each domain frame, the person box is chosen as the pipeline does
(inference.py step 3: persons >= 0.35, nearest to the ball, else largest;
the ball reference here is the labelled ball centre). RTMPose-m is run from the
COCO YOLOX-M box (current pipeline = reference) and from each other detector's
box; keypoint distances are reported in person-height fractions and ball
radii (labels), for keypoints the reference scores >= 0.35.

  python person_box_pose.py --ref-dets coco_yolox_m_640 --dets football_yolox_s_box1_latest_640 ...
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
from common.yolox_onnx import make_session  # noqa: E402
from pose_compare import DATA, crop, run  # noqa: E402

GROUPS = {"hips": [11, 12], "knees": [13, 14], "ankles": [15, 16], "heels": [24, 25], "toes": [20, 21, 22, 23]}
PERSON_THR = 0.35


def dist_to_box(x, y, b):
    return float(np.hypot(max(b[0] - x, 0.0, x - b[2]), max(b[1] - y, 0.0, y - b[3])))


def pick(persons, ball):
    p = [q for q in persons if q[4] >= PERSON_THR]
    if not p:
        return None
    if ball is not None:
        cx, cy = (ball[0] + ball[2]) / 2, (ball[1] + ball[3]) / 2
        return min(p, key=lambda q: dist_to_box(cx, cy, q))[:4]
    return max(p, key=lambda q: (q[2] - q[0]) * (q[3] - q[1]))[:4]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref-dets", required=True)
    ap.add_argument("--dets", nargs="+", required=True)
    ap.add_argument("--pose", default=str(HERE.parent.parent / "models/rtmpose_m_halpe26_256x192.onnx"))
    ap.add_argument("--out", default=str(HERE.parent / "results/person_box_pose.json"))
    a = ap.parse_args()
    labels = json.loads((HERE.parent / "domain_eval/domain_eval_labels.json").read_text())["frames"]
    load = lambda n: json.loads((HERE.parent / f"results/domain/{n}_dets.json").read_text())  # noqa: E731
    ref_d, dets = load(a.ref_dets), {n: load(n) for n in a.dets}
    sess = make_session(a.pose, "cuda")
    acc = {n: {"no_box": 0, "ref_no_box": 0, "same_person_iou>0.5": 0, "n": 0, "per_clip": {},
               **{g: {"frac": [], "rad": []} for g in GROUPS}} for n in a.dets}
    for r in labels:
        key = r["file"] if r["file"] in ref_d else str(r["id"])
        img = None
        rb = pick(ref_d[key]["person"], r.get("ball"))
        ph = (r["person"][3] - r["person"][1]) if r["person"] else None
        rad = (r.get("diam_label") or 0) / 2
        kr = None
        for n in a.dets:
            A = acc[n]
            A["n"] += 1
            b = pick(dets[n][key]["person"], r.get("ball"))
            if b is None:
                A["no_box"] += 1
            if rb is None:
                A["ref_no_box"] += 1
            if b is None or rb is None or ph is None:
                continue
            if img is None:
                img = cv2.imread(str(DATA / "frames" / r["file"]))
                kr = run(sess, *crop(img, rb))
            kv = run(sess, *crop(img, b))
            ix = max(0, min(b[2], rb[2]) - max(b[0], rb[0])) * max(0, min(b[3], rb[3]) - max(b[1], rb[1]))
            u = (b[2] - b[0]) * (b[3] - b[1]) + (rb[2] - rb[0]) * (rb[3] - rb[1]) - ix
            A["same_person_iou>0.5"] += int(ix / u > 0.5)
            d = np.hypot(*(kv[:, :2] - kr[:, :2]).T)
            clip = r.get("clip", "?")
            for g, idx in GROUPS.items():
                for i in idx:
                    if kr[i, 2] >= 0.35:
                        A[g]["frac"].append(float(d[i] / ph))
                        if rad > 0:
                            A[g]["rad"].append(float(d[i] / rad))
                            A["per_clip"].setdefault(clip, []).append(float(d[i] / rad))
    out = {}
    for n, A in acc.items():
        res = {k: A[k] for k in ("n", "no_box", "ref_no_box", "same_person_iou>0.5")}
        for g in GROUPS:
            f, rr = np.array(A[g]["frac"]), np.array(A[g]["rad"])
            res[g] = {"n": len(f), "median_frac_h": round(float(np.median(f)), 4), "p90_frac_h": round(float(np.percentile(f, 90)), 4),
                      "median_ball_radii": round(float(np.median(rr)), 3), "p90_ball_radii": round(float(np.percentile(rr, 90)), 3),
                      "share_over_1_radius": round(float((rr > 1).mean()), 3)}
        res["per_clip_p90_ball_radii"] = {c: round(float(np.percentile(v, 90)), 2) for c, v in A["per_clip"].items()}
        out[n] = res
        print(n, json.dumps(res))
    Path(a.out).write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
