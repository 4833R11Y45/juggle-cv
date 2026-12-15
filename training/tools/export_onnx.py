"""Export a trained YOLOX checkpoint to ONNX exactly in the layout of Megvii's
release ONNX files used by the pipeline: input `images` (1,3,H,W) float32 BGR
0-255 (no normalisation), output `output` (1, N, 5+num_classes) with raw
(not grid-decoded) box regressions, objectness and class scores already
passed through sigmoid (YOLOX head with decode_in_inference=False).

Then simplifies with onnxsim and checks ONNX Runtime output against PyTorch on
real images (max/mean abs difference of the decoded scores and of the raw
regressions). Writes <out>.onnx and <out>.export.json.

  python export_onnx.py --exp yolox_exps/football_yolox_s.py --ckpt best_ckpt.pth --size 640 --out export/football_yolox_s_640
"""

from __future__ import annotations

import argparse
import glob
import json
import os
from pathlib import Path

import cv2
import numpy as np
import onnx
import onnxruntime as ort
import torch
from onnxsim import simplify
from yolox.exp import get_exp
from yolox.models.network_blocks import SiLU
from yolox.utils import replace_module


def letterbox(img, size):
    r = min(size / img.shape[0], size / img.shape[1])
    nh, nw = int(round(img.shape[0] * r)), int(round(img.shape[1] * r))
    pad = np.full((size, size, 3), 114, np.uint8)
    pad[:nh, :nw] = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR if r < 1 else cv2.INTER_CUBIC)
    return pad.transpose(2, 0, 1)[None].astype(np.float32)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--size", type=int, default=640)
    ap.add_argument("--out", required=True)
    ap.add_argument("--opset", type=int, default=17)
    ap.add_argument("--check-images", default=os.path.expanduser("~/football_cv_data/yolox_ds/val/*.jpg"))
    a = ap.parse_args()
    exp = get_exp(a.exp, None)
    model = exp.get_model()
    ck = torch.load(a.ckpt, map_location="cpu")
    model.load_state_dict(ck["model"] if "model" in ck else ck)
    model = replace_module(model, torch.nn.SiLU, SiLU)
    model.eval()
    model.head.decode_in_inference = False
    dummy = torch.zeros(1, 3, a.size, a.size)
    raw_path = a.out + ".raw.onnx"
    torch.onnx.export(model, dummy, raw_path, input_names=["images"], output_names=["output"],
                      opset_version=a.opset, do_constant_folding=True)
    m = onnx.load(raw_path)
    ms, ok = simplify(m)
    assert ok, "onnxsim check failed"
    onnx.save(ms, a.out + ".onnx")
    os.remove(raw_path)
    sess = ort.InferenceSession(a.out + ".onnx", providers=["CPUExecutionProvider"])
    files = sorted(glob.glob(a.check_images))[:: max(1, len(glob.glob(a.check_images)) // 20)][:20]
    diffs_raw, diffs_score = [], []
    with torch.no_grad():
        for f in files:
            x = letterbox(cv2.imread(f), a.size)
            pt = model(torch.from_numpy(x)).numpy()
            ox = sess.run(None, {"images": x})[0]
            diffs_raw.append(float(np.abs(pt[..., :4] - ox[..., :4]).max()))
            sp = pt[..., 4:5] * pt[..., 5:]
            so = ox[..., 4:5] * ox[..., 5:]
            diffs_score.append(float(np.abs(sp - so).max()))
    rep = {"onnx": a.out + ".onnx", "opset": a.opset, "input": [1, 3, a.size, a.size],
           "output_shape": list(sess.get_outputs()[0].shape), "check_images": len(files),
           "max_abs_diff_raw_box": max(diffs_raw), "max_abs_diff_score": max(diffs_score),
           "ckpt": a.ckpt, "exp": a.exp}
    Path(a.out + ".export.json").write_text(json.dumps(rep, indent=1))
    print(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()
