"""Per-Conv INT8 sensitivity of an RTMPose model, then a mixed-precision model
that keeps the sensitive convs (and the SimCC head) in float.

  python pose_int8_sensitivity.py --model rtmpose_t.onnx [--thr 0.97]

Sensitivity = share of keypoint SimCC argmaxes within 2 px (4 bins) of the
fp32 model when ONLY that conv is quantised, on 10 held-out training person
crops (calibration on 40 other training crops; no domain-eval frames).
Writes <model>_int8_mixed.onnx and <model>.int8_sensitivity.json.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np
import onnx
import onnxruntime as ort
from onnx import version_converter
from onnxruntime.quantization import QuantFormat, QuantType, quantize_static
from onnxruntime.quantization.shape_inference import quant_pre_process

logging.disable(logging.WARNING)
sys.path.insert(0, str(Path(__file__).resolve().parent))
from pose_compare import crop  # noqa: E402
from quantize_pose import DS, Reader, calib_items, downstream_of_last_conv  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--thr", type=float, default=0.97)
    a = ap.parse_args()
    base = a.model[:-5]
    tmp = Path(tempfile.mkdtemp())
    m = onnx.load(a.model)
    onnx.save(version_converter.convert_version(m, 17), tmp / "op17.onnx")
    quant_pre_process(str(tmp / "op17.onnx"), str(tmp / "pre.onnx"))
    pre = onnx.load(tmp / "pre.onnx")
    name = pre.graph.input[0].name
    calib = calib_items(40)
    test = calib_items(400, seed=9)[-10:]
    X = [crop(cv2.imread(str(DS / "train" / f)), (x, y, x + w, y + h))[0] for f, (x, y, w, h) in test]
    ref_s = ort.InferenceSession(a.model, providers=["CPUExecutionProvider"])
    ref = [ref_s.run(None, {name: x}) for x in X]

    def score(path):
        s = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        out = []
        for x, r in zip(X, ref):
            o = s.run(None, {name: x})
            out += [(np.abs(o[i].argmax(-1) - r[i].argmax(-1)) <= 4).mean() for i in (0, 1)]
        return float(np.mean(out))

    def quant(path, exclude):
        quantize_static(str(tmp / "pre.onnx"), str(path), Reader(list(calib), name), quant_format=QuantFormat.QDQ,
                        activation_type=QuantType.QUInt8, weight_type=QuantType.QInt8, per_channel=True,
                        nodes_to_exclude=exclude,
                        extra_options={"ActivationSymmetric": False, "WeightSymmetric": True})

    head = downstream_of_last_conv(pre)
    convs = [n.name for n in pre.graph.node if n.op_type == "Conv" and n.name not in head]
    sens = {}
    for c in convs:
        quant(tmp / "one.onnx", [n.name for n in pre.graph.node if n.name != c])
        sens[c] = score(tmp / "one.onnx")
        print(c, round(sens[c], 3), flush=True)
    keep_float = [c for c, v in sens.items() if v < a.thr]
    # mixed model: quantise everything except sensitive convs and the head
    out = base + "_int8_mixed.onnx"
    quant(out, keep_float + head)
    rep = {"sensitivity_within2px": sens, "threshold": a.thr, "float_convs": keep_float,
           "quantised_convs": len(convs) - len(keep_float), "head_nodes_float": len(head),
           "mixed_within2px": score(out), "path": out}
    Path(base + ".int8_sensitivity.json").write_text(json.dumps(rep, indent=1))
    print(json.dumps({k: v for k, v in rep.items() if k != "sensitivity_within2px"}))


if __name__ == "__main__":
    main()
