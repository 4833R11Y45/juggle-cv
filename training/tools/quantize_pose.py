"""FP16 and static INT8 (QDQ) versions of an RTMPose ONNX model.

  python quantize_pose.py --model rtmpose_t.onnx [--calib-n 300]

Calibration inputs: person crops (same affine/normalisation as the pipeline)
from Open Images TRAIN images of the training set (never the domain eval
frames). Persons smaller than 64 px tall are skipped.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import cv2
import numpy as np
import onnx
from onnxruntime.quantization import CalibrationDataReader, QuantFormat, QuantType, quantize_static
from onnxruntime.quantization.shape_inference import quant_pre_process

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from pose_compare import crop  # noqa: E402

DS = Path.home() / "football_cv_data/yolox_ds"


def calib_items(n, seed=0):
    d = json.loads((DS / "annotations/train.json").read_text())
    imgs = {i["id"]: i["file_name"] for i in d["images"] if i["file_name"].startswith("oi_train")}
    cands = [(imgs[a["image_id"]], a["bbox"]) for a in d["annotations"]
             if a["category_id"] == 1 and a["image_id"] in imgs and a["bbox"][3] >= 64]
    random.Random(seed).shuffle(cands)
    return cands[:n]


class Reader(CalibrationDataReader):
    def __init__(self, items, name):
        self.items, self.name = list(items), name

    def get_next(self):
        if not self.items:
            return None
        f, (x, y, w, h) = self.items.pop()
        x_in = crop(cv2.imread(str(DS / "train" / f)), (x, y, x + w, y + h))[0]
        return {self.name: x_in}


def downstream_of_last_conv(model):
    g = model.graph
    last = [n for n in g.node if n.op_type == "Conv"][-1]
    names, frontier = {last.name}, set(last.output)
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
    ap.add_argument("--calib-n", type=int, default=300)
    ap.add_argument("--fp-head", action="store_true",
                    help="keep the SimCC head (last Conv and everything downstream: GAU, cls_x/cls_y) in float")
    a = ap.parse_args()
    base = a.model[:-5]
    from onnxconverter_common import float16
    m = onnx.load(a.model)
    onnx.save(float16.convert_float_to_float16(m, keep_io_types=True), base + "_fp16.onnx")
    pre = base + ".pre.onnx"
    # per-channel DequantizeLinear needs opset >= 13; the released RTMPose files are older opset
    up = base + ".op17.onnx"
    from onnx import version_converter
    onnx.save(version_converter.convert_version(m, 17), up)
    quant_pre_process(up, pre)
    items = calib_items(a.calib_n)
    excl = downstream_of_last_conv(onnx.load(pre)) if a.fp_head else []
    out = base + ("_int8_fphead.onnx" if a.fp_head else "_int8.onnx")
    quantize_static(pre, out, Reader(items, m.graph.input[0].name), quant_format=QuantFormat.QDQ,
                    activation_type=QuantType.QUInt8, weight_type=QuantType.QInt8, per_channel=True, nodes_to_exclude=excl,
                    extra_options={"ActivationSymmetric": False, "WeightSymmetric": True})
    Path(pre).unlink()
    Path(up).unlink()
    rep = {"fp16": base + "_fp16.onnx", "int8": out, "calib_person_crops": len(items), "excluded_nodes": len(excl)}
    Path(base + (".quant_fphead.json" if a.fp_head else ".quant.json")).write_text(json.dumps(rep, indent=1))
    print(json.dumps(rep))


if __name__ == "__main__":
    main()
