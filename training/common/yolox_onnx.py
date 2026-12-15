"""Stand-alone YOLOX ONNX Runtime runner used by the training/evaluation scripts.

It replicates the pre/post-processing of the pipeline's wrapper
(src/juggle_cv/models/yolox.py, itself following Megvii's
demo/ONNXRuntime/onnx_inference.py): top-left letterbox padded with 114,
BGR 0-255 float input without normalisation, grid/stride decode outside the
graph, per-class NMS. It is a copy (not an import) so that evaluations here
do not change when the pipeline code is edited.
"""

from __future__ import annotations

import time

import cv2
import numpy as np
import onnxruntime as ort


def make_session(path: str, device: str = "cuda", threads: int = 0) -> ort.InferenceSession:
    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    opts.log_severity_level = 3
    if threads:
        opts.intra_op_num_threads = threads
        opts.inter_op_num_threads = 1
    if device == "cuda":
        if hasattr(ort, "preload_dlls"):
            try:
                ort.preload_dlls()
            except Exception:
                pass
        prov = ["CUDAExecutionProvider", "CPUExecutionProvider"]
    else:
        prov = ["CPUExecutionProvider"]
    return ort.InferenceSession(path, sess_options=opts, providers=prov)


def nms(boxes: np.ndarray, scores: np.ndarray, iou_thr: float) -> np.ndarray:
    if len(boxes) == 0:
        return np.zeros(0, np.int64)
    x1, y1, x2, y2 = boxes.T
    areas = (x2 - x1).clip(0) * (y2 - y1).clip(0)
    order = scores.argsort()[::-1]
    keep = []
    while order.size:
        i = order[0]
        keep.append(int(i))
        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])
        inter = (xx2 - xx1).clip(0) * (yy2 - yy1).clip(0)
        iou = inter / (areas[i] + areas[order[1:]] - inter + 1e-9)
        order = order[1:][iou <= iou_thr]
    return np.asarray(keep, np.int64)


class YoloxOnnx:
    """classes: mapping name -> output class index, e.g. {"person": 0, "ball": 32}."""

    def __init__(self, path: str, classes: dict[str, int], device: str = "cuda", threads: int = 0):
        self.sess = make_session(path, device, threads)
        inp = self.sess.get_inputs()[0]
        self.input_name = inp.name
        self.in_dtype = np.float16 if "float16" in inp.type else np.float32
        self.h, self.w = int(inp.shape[2]), int(inp.shape[3])
        self.classes = classes
        grids, strides = [], []
        for s in (8, 16, 32):
            hs, ws = self.h // s, self.w // s
            xv, yv = np.meshgrid(np.arange(ws), np.arange(hs))
            grids.append(np.stack((xv, yv), 2).reshape(-1, 2))
            strides.append(np.full((hs * ws, 1), s))
        self.grids = np.concatenate(grids).astype(np.float32)
        self.strides = np.concatenate(strides).astype(np.float32)

    def preprocess(self, image: np.ndarray):
        r = min(self.h / image.shape[0], self.w / image.shape[1])
        nh, nw = int(round(image.shape[0] * r)), int(round(image.shape[1] * r))
        padded = np.full((self.h, self.w, 3), 114, np.uint8)
        interp = cv2.INTER_LINEAR if r < 1 else cv2.INTER_CUBIC
        padded[:nh, :nw] = cv2.resize(image, (nw, nh), interpolation=interp)
        blob = padded.transpose(2, 0, 1)[None].astype(self.in_dtype)
        return np.ascontiguousarray(blob), r

    def raw(self, blob: np.ndarray) -> np.ndarray:
        return self.sess.run(None, {self.input_name: blob})[0]

    def postprocess(self, raw: np.ndarray, r: float, thr: dict[str, float], nms_iou: float = 0.45):
        out = raw[0].astype(np.float32)
        xy = (out[:, :2] + self.grids) * self.strides
        wh = np.exp(np.clip(out[:, 2:4], -10, 10)) * self.strides
        cls_scores = out[:, 5:] * out[:, 4:5]
        res = {}
        for name, t in thr.items():
            s = cls_scores[:, self.classes[name]]
            m = s >= t
            if not m.any():
                res[name] = (np.zeros((0, 4), np.float32), np.zeros(0, np.float32))
                continue
            c, sz = xy[m], wh[m]
            b = np.concatenate([c - sz / 2, c + sz / 2], 1) / r
            keep = nms(b, s[m], nms_iou)
            res[name] = (b[keep].astype(np.float32), s[m][keep].astype(np.float32))
        return res

    def __call__(self, image: np.ndarray, thr: dict[str, float], nms_iou: float = 0.45):
        blob, r = self.preprocess(image)
        return self.postprocess(self.raw(blob), r, thr, nms_iou)

    def detect_crop(self, image, x0, y0, side, thr, nms_iou=0.45):
        """Pipeline-style ROI pass: square crop, letterboxed to the input (upsampled)."""
        crop = image[y0:y0 + side, x0:x0 + side]
        res = self(crop, thr, nms_iou)
        return {k: (b + np.array([x0, y0, x0, y0], np.float32), s) for k, (b, s) in res.items()}


def timed(fn, *a, **k):
    t = time.perf_counter()
    out = fn(*a, **k)
    return out, time.perf_counter() - t
