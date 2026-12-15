"""FP16 and static INT8 (QDQ) versions of a YOLOX ONNX model.

  python quantize.py --model X.onnx --fp16 --int8 [--calib-n 300] [--exclude-head]

FP16: onnxconverter-common float16 conversion with keep_io_types=True, so the
  model still takes and returns float32 (no change for the pipeline wrapper).
INT8: onnxruntime.quantization.quantize_static, QDQ format, per-channel
  symmetric int8 weights, uint8 activations, calibration on letterboxed
  TRAINING images (Open Images train + box2boxcam train crops; never the
  domain evaluation frames). --exclude-head keeps the final 1x1 prediction
  convolutions (reg/obj/cls) and everything after them in float.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import random
from pathlib import Path

import cv2
import numpy as np
import onnx
from onnxruntime.quantization import (CalibrationDataReader, CalibrationMethod, QuantFormat, QuantType,
                                      quantize_static)
from onnxruntime.quantization.shape_inference import quant_pre_process


def letterbox(img, size):
    r = min(size / img.shape[0], size / img.shape[1])
    nh, nw = int(round(img.shape[0] * r)), int(round(img.shape[1] * r))
    pad = np.full((size, size, 3), 114, np.uint8)
    pad[:nh, :nw] = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR if r < 1 else cv2.INTER_CUBIC)
    return pad.transpose(2, 0, 1)[None].astype(np.float32)


class Reader(CalibrationDataReader):
    def __init__(self, files, size, name):
        self.files, self.size, self.name = list(files), size, name

    def get_next(self):
        if not self.files:
            return None
        return {self.name: letterbox(cv2.imread(self.files.pop()), self.size)}


def calib_files(n, seed=0):
    root = os.path.expanduser("~/football_cv_data/yolox_ds/train")
    full = sorted(glob.glob(f"{root}/oi_train__*.jpg")) + sorted(glob.glob(f"{root}/b2b_train*.jpg"))
    crops = sorted(glob.glob(f"{root}/crop_*.jpg"))
    rng = random.Random(seed)
    return rng.sample(full, n // 2) + rng.sample(crops, n - n // 2)


def head_nodes(model):
    """Names of the final reg/obj/cls 1x1 convs and every node downstream of them."""
    g = model.graph
    convs = [n for n in g.node if n.op_type == "Conv" and any(k in n.name for k in ("reg_preds", "obj_preds", "cls_preds"))]
    if not convs:  # names lost by simplification: take the last 9 convs (3 levels x reg/obj/cls)
        convs = [n for n in g.node if n.op_type == "Conv"][-9:]
    names = {n.name for n in convs}
    frontier = {o for n in convs for o in n.output}
    changed = True
    while changed:
        changed = False
        for n in g.node:
            if n.name not in names and any(i in frontier for i in n.input):
                names.add(n.name)
                frontier.update(n.output)
                changed = True
    return sorted(names)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--fp16", action="store_true")
    ap.add_argument("--int8", action="store_true")
    ap.add_argument("--calib-n", type=int, default=300)
    ap.add_argument("--exclude-head", action="store_true")
    ap.add_argument("--method", default="minmax", choices=["minmax", "percentile", "entropy"])
    a = ap.parse_args()
    base = a.model[:-5]
    m = onnx.load(a.model)
    size = m.graph.input[0].type.tensor_type.shape.dim[2].dim_value
    rep = {}
    if a.fp16:
        from onnxconverter_common import float16
        m16 = float16.convert_float_to_float16(m, keep_io_types=True)
        onnx.save(m16, base + "_fp16.onnx")
        rep["fp16"] = base + "_fp16.onnx"
    if a.int8:
        pre = base + ".pre.onnx"
        quant_pre_process(a.model, pre)
        files = calib_files(a.calib_n)
        excl = head_nodes(onnx.load(pre)) if a.exclude_head else []
        suffix = "_int8" + ("_fphead" if a.exclude_head else "") + ("" if a.method == "minmax" else "_" + a.method)
        meth = {"minmax": CalibrationMethod.MinMax, "percentile": CalibrationMethod.Percentile,
                "entropy": CalibrationMethod.Entropy}[a.method]
        quantize_static(pre, base + suffix + ".onnx", Reader(files, size, m.graph.input[0].name),
                        quant_format=QuantFormat.QDQ, activation_type=QuantType.QUInt8, weight_type=QuantType.QInt8,
                        per_channel=True, calibrate_method=meth, nodes_to_exclude=excl,
                        extra_options={"ActivationSymmetric": False, "WeightSymmetric": True,
                                       "CalibPercentile": 99.999})
        os.remove(pre)
        rep["int8"] = {"path": base + suffix + ".onnx", "calib_images": len(files), "calib_files_sample": files[:5],
                       "excluded_nodes": len(excl), "method": a.method}
    tag = "_".join(sorted(rep)) + ("_fphead" if a.exclude_head else "") + ("" if a.method == "minmax" else "_" + a.method)
    Path(base + f".quant_{tag}.json").write_text(json.dumps(rep, indent=1))
    print(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()
