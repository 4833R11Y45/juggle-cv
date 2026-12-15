"""Thin YOLOX (Megvii, COCO-80, Apache-2.0) wrapper around ONNX Runtime.

Pre/post-processing follows the official ``demo/ONNXRuntime/onnx_inference.py``
of the YOLOX repository: top-left aligned letterbox padded with 114, BGR
0-255 input without normalisation, grid/stride decoding of the raw head
output, class-aware NMS.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .runtime import create_session


@dataclass
class Detections:
    boxes: np.ndarray  # (N, 4) x1, y1, x2, y2 in source-image pixels
    scores: np.ndarray  # (N,)
    classes: np.ndarray  # (N,) detector class indices

    def of_class(self, cls: int) -> Detections:
        m = self.classes == cls
        return Detections(self.boxes[m], self.scores[m], self.classes[m])

    @staticmethod
    def empty() -> Detections:
        return Detections(np.zeros((0, 4), np.float32), np.zeros(0, np.float32), np.zeros(0, np.int64))


def nms(boxes: np.ndarray, scores: np.ndarray, iou_thr: float) -> np.ndarray:
    """Plain greedy NMS. Returns kept indices sorted by score."""
    if len(boxes) == 0:
        return np.zeros(0, np.int64)
    x1, y1, x2, y2 = boxes.T
    areas = (x2 - x1).clip(0) * (y2 - y1).clip(0)
    order = scores.argsort()[::-1]
    keep: list[int] = []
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


class YOLOX:
    def __init__(self, model_path: str, device: str = "auto", threads: int = 0) -> None:
        self.session = create_session(model_path, device, threads)
        inp = self.session.get_inputs()[0]
        self.input_name = inp.name
        h, w = inp.shape[2], inp.shape[3]
        if not isinstance(h, int) or not isinstance(w, int):
            raise ValueError("expected a YOLOX ONNX model with a static input size")
        self.input_hw = (h, w)
        self._grids, self._strides = self._make_grids(h, w)

    @staticmethod
    def _make_grids(h: int, w: int) -> tuple[np.ndarray, np.ndarray]:
        grids, strides = [], []
        for s in (8, 16, 32):
            hs, ws = h // s, w // s
            xv, yv = np.meshgrid(np.arange(ws), np.arange(hs))
            grids.append(np.stack((xv, yv), 2).reshape(-1, 2))
            strides.append(np.full((hs * ws, 1), s))
        return np.concatenate(grids).astype(np.float32), np.concatenate(strides).astype(np.float32)

    def preprocess(self, image: np.ndarray) -> tuple[np.ndarray, float]:
        h, w = self.input_hw
        r = min(h / image.shape[0], w / image.shape[1])
        nh, nw = int(round(image.shape[0] * r)), int(round(image.shape[1] * r))
        padded = np.full((h, w, 3), 114, np.uint8)
        interp = cv2.INTER_LINEAR if r < 1 else cv2.INTER_CUBIC
        padded[:nh, :nw] = cv2.resize(image, (nw, nh), interpolation=interp)
        blob = padded.transpose(2, 0, 1)[None].astype(np.float32)
        return np.ascontiguousarray(blob), r

    def postprocess(
        self,
        raw: np.ndarray,
        ratio: float,
        score_thr: dict[int, float],
        nms_iou: float,
    ) -> Detections:
        out = raw[0]
        xy = (out[:, :2] + self._grids) * self._strides
        wh = np.exp(np.clip(out[:, 2:4], -10, 10)) * self._strides
        obj = out[:, 4:5]
        cls_scores = out[:, 5:] * obj
        boxes_all, scores_all, classes_all = [], [], []
        for cls, thr in score_thr.items():
            s = cls_scores[:, cls]
            m = s >= thr
            if not m.any():
                continue
            c = xy[m]
            sz = wh[m]
            b = np.concatenate([c - sz / 2, c + sz / 2], 1) / ratio
            keep = nms(b, s[m], nms_iou)
            boxes_all.append(b[keep])
            scores_all.append(s[m][keep])
            classes_all.append(np.full(len(keep), cls, np.int64))
        if not boxes_all:
            return Detections.empty()
        return Detections(
            np.concatenate(boxes_all).astype(np.float32),
            np.concatenate(scores_all).astype(np.float32),
            np.concatenate(classes_all),
        )

    def __call__(self, image: np.ndarray, score_thr: dict[int, float], nms_iou: float = 0.45) -> Detections:
        blob, r = self.preprocess(image)
        raw = self.session.run(None, {self.input_name: blob})[0]
        return self.postprocess(raw, r, score_thr, nms_iou)
