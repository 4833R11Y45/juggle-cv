"""Compare RTMPose Halpe-26 variants with the pipeline's current RTMPose-m on the
domain evaluation frames.

The reference is RTMPose-m (fp32), not ground truth: the numbers are the
change a swap would cause, not absolute accuracy. All variants get the same
person box (the hand-checked main-person label), so detector differences are
excluded. Pre/post-processing replicates src/juggle_cv/models/rtmpose.py
(bbox padding 1.25, affine crop 192x256, ImageNet mean/std on RGB, SimCC
argmax with split ratio 2).

  python pose_compare.py --ref M.onnx --variants t.onnx s.onnx ... --out results/pose_compare.json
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
from common.yolox_onnx import make_session  # noqa: E402

DATA = Path.home() / "football_cv_data/domain_eval"
MEAN = np.array([123.675, 116.28, 103.53], np.float32)
STD = np.array([58.395, 57.12, 57.375], np.float32)
NAMES = ["nose", "left_eye", "right_eye", "left_ear", "right_ear", "left_shoulder", "right_shoulder", "left_elbow",
         "right_elbow", "left_wrist", "right_wrist", "left_hip", "right_hip", "left_knee", "right_knee", "left_ankle",
         "right_ankle", "head", "neck", "hip", "left_big_toe", "right_big_toe", "left_small_toe", "right_small_toe",
         "left_heel", "right_heel"]
GROUPS = {"knees": [13, 14], "ankles": [15, 16], "heels": [24, 25], "toes": [20, 21, 22, 23],
          "feet_and_knees": [13, 14, 15, 16, 20, 21, 22, 23, 24, 25], "all": list(range(26))}


def crop(image, box, w=192, h=256):
    x1, y1, x2, y2 = box
    c = np.array([(x1 + x2) / 2, (y1 + y2) / 2], np.float32)
    bw, bh = (x2 - x1) * 1.25, (y2 - y1) * 1.25
    if bw > bh * w / h:
        bh = bw * h / w
    else:
        bw = bh * w / h
    sx, sy = w / bw, h / bh
    M = np.array([[sx, 0, w / 2 - c[0] * sx], [0, sy, h / 2 - c[1] * sy]], np.float32)
    img = cv2.warpAffine(image, M, (w, h), flags=cv2.INTER_LINEAR)
    x = ((img[:, :, ::-1].astype(np.float32) - MEAN) / STD).transpose(2, 0, 1)[None]
    return np.ascontiguousarray(x), c, np.array([bw, bh], np.float32)


def run(sess, x, c, s, w=192, h=256):
    inp = sess.get_inputs()[0]
    if "float16" in inp.type:
        x = x.astype(np.float16)
    sx_, sy_ = sess.run(None, {inp.name: x})
    sx_, sy_ = sx_[0].astype(np.float32), sy_[0].astype(np.float32)
    kx, ky = sx_.argmax(1) / 2.0, sy_.argmax(1) / 2.0
    score = 0.5 * (sx_.max(1) + sy_.max(1))
    px = (kx / w - 0.5) * s[0] + c[0]
    py = (ky / h - 0.5) * s[1] + c[1]
    return np.stack([px, py, score], 1)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", required=True)
    ap.add_argument("--variants", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--min-score", type=float, default=0.35)
    a = ap.parse_args()
    labels = json.loads((HERE.parent / "domain_eval/domain_eval_labels.json").read_text())["frames"]
    ref = make_session(a.ref, "cpu")
    vs = {Path(v).name: make_session(v, "cpu") for v in a.variants}
    acc = {k: {"d_box": [], "d_rad": [], "grp": [], "kp": [], "lr_swap": 0, "n": 0} for k in vs}
    for r in labels:
        if r["person"] is None:
            continue
        img = cv2.imread(str(DATA / "frames" / r["file"]))
        x, c, s = crop(img, r["person"])
        kr = run(ref, x, c, s)
        ph = r["person"][3] - r["person"][1]
        rad = (r.get("diam_label") or 0) / 2
        for k, sess in vs.items():
            kv = run(sess, x, c, s)
            d = np.hypot(*(kv[:, :2] - kr[:, :2]).T)
            ok = kr[:, 2] >= a.min_score
            A = acc[k]
            A["n"] += 1
            for i in np.where(ok)[0]:
                A["kp"].append(int(i))
                A["d_box"].append(float(d[i] / ph))
                A["d_rad"].append(float(d[i] / rad) if rad > 0 else np.nan)
            # left/right swap of feet: variant's left ankle closer to ref right ankle than to ref left
            for li, ri in ((15, 16), (24, 25), (20, 21)):
                if ok[li] and ok[ri]:
                    dl = np.hypot(*(kv[li, :2] - kr[li, :2]))
                    dx = np.hypot(*(kv[li, :2] - kr[ri, :2]))
                    if dx < dl and np.hypot(*(kr[li, :2] - kr[ri, :2])) > 0.05 * ph:
                        A["lr_swap"] += 1
    out = {}
    for k, A in acc.items():
        kp = np.array(A["kp"])
        db, dr = np.array(A["d_box"]), np.array(A["d_rad"])
        res = {"frames": A["n"], "feet_left_right_swaps": A["lr_swap"]}
        for g, idx in GROUPS.items():
            m = np.isin(kp, idx)
            drg = dr[m][~np.isnan(dr[m])]
            res[g] = {"n": int(m.sum()),
                      "median_frac_person_h": float(np.median(db[m])), "p90_frac_person_h": float(np.percentile(db[m], 90)),
                      "median_ball_radii": float(np.median(drg)) if len(drg) else None,
                      "p90_ball_radii": float(np.percentile(drg, 90)) if len(drg) else None,
                      "share_within_0.5_ball_radius": float((drg <= 0.5).mean()) if len(drg) else None,
                      "share_within_1_ball_radius": float((drg <= 1.0).mean()) if len(drg) else None}
        out[k] = res
        print(k, {g: (round(res[g]["median_ball_radii"] or -1, 3), round(res[g]["p90_ball_radii"] or -1, 3),
                      round(res[g]["share_within_0.5_ball_radius"] or -1, 3)) for g in GROUPS}, "swaps", A["lr_swap"], flush=True)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    prev = json.loads(Path(a.out).read_text()) if Path(a.out).exists() else {}
    prev.update(out)
    Path(a.out).write_text(json.dumps(prev, indent=1))


if __name__ == "__main__":
    main()
