"""Make YOLOX upsample Resize nodes NNAPI/CoreML-partitionable: replace the
'scales' input by a constant 'sizes' (from shape inference) and verify the
outputs are identical on random input.

  python fix_resize_static.py in.onnx out.onnx
"""

import sys

import numpy as np
import onnx
import onnxruntime as ort
from onnx import helper, numpy_helper, shape_inference

src, dst = sys.argv[1], sys.argv[2]
m = shape_inference.infer_shapes(onnx.load(src))
shapes = {v.name: [d.dim_value for d in v.type.tensor_type.shape.dim] for v in m.graph.value_info}
for n in m.graph.node:
    if n.op_type != "Resize":
        continue
    out = shapes[n.output[0]]
    assert all(out), (n.name, out)
    name = n.name.replace("/", "_") + "_sizes"
    m.graph.initializer.append(numpy_helper.from_array(np.array(out, np.int64), name))
    ins = list(n.input) + [""] * (4 - len(n.input))
    ins[1], ins[2], ins[3] = "", "", name  # roi, scales empty; sizes constant
    del n.input[:]
    n.input.extend(ins)
onnx.checker.check_model(m)
onnx.save(m, dst)
x = np.random.default_rng(0).uniform(0, 255, [d.dim_value for d in m.graph.input[0].type.tensor_type.shape.dim]).astype(np.float32)
a = ort.InferenceSession(src, providers=["CPUExecutionProvider"]).run(None, {m.graph.input[0].name: x})[0]
b = ort.InferenceSession(dst, providers=["CPUExecutionProvider"]).run(None, {m.graph.input[0].name: x})[0]
print("max_abs_diff", float(np.abs(a - b).max()))
