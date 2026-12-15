"""Thin RTMPose (OpenMMLab, Apache-2.0) top-down wrapper around ONNX Runtime.

The model is ``rtmpose-m_simcc-body7_pt-body7-halpe26_700e-256x192`` exported by
OpenMMLab's mmdeploy SDK. Pre/post-processing follows the ``pipeline.json``
shipped inside the model zip (bbox padding 1.25, affine crop, ImageNet mean/std
in RGB) and the SimCC decoding used by ``rtmlib``.
"""

from __future__ import annotations

import cv2
import numpy as np

from .runtime import create_session

MEAN = np.array([123.675, 116.28, 103.53], np.float32)
STD = np.array([58.395, 57.12, 57.375], np.float32)
BBOX_PADDING = 1.25

HALPE26_NAMES = [
    "nose", "left_eye", "right_eye", "left_ear", "right_ear",
    "left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
    "left_wrist", "right_wrist", "left_hip", "right_hip",
    "left_knee", "right_knee", "left_ankle", "right_ankle",
    "head", "neck", "hip",
    "left_big_toe", "right_big_toe", "left_small_toe", "right_small_toe",
    "left_heel", "right_heel",
]  # fmt: skip
KP = {n: i for i, n in enumerate(HALPE26_NAMES)}


def _bbox_to_center_scale(box: np.ndarray, aspect: float) -> tuple[np.ndarray, np.ndarray]:
    x1, y1, x2, y2 = box
    center = np.array([(x1 + x2) / 2, (y1 + y2) / 2], np.float32)
    w, h = (x2 - x1) * BBOX_PADDING, (y2 - y1) * BBOX_PADDING
    if w > h * aspect:
        h = w / aspect
    else:
        w = h * aspect
    return center, np.array([w, h], np.float32)


class RTMPose:
    def __init__(self, model_path: str, device: str = "auto", threads: int = 0) -> None:
        self.session = create_session(model_path, device, threads)
        inp = self.session.get_inputs()[0]
        self.input_name = inp.name
        self.input_hw = (int(inp.shape[2]), int(inp.shape[3]))  # (256, 192)
        self.simcc_split = 2.0

    def _crop(self, image: np.ndarray, box: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        h, w = self.input_hw
        center, scale = _bbox_to_center_scale(box, w / h)
        # Affine that maps the (scaled) box onto the model input.
        sx = w / scale[0]
        sy = h / scale[1]
        mat = np.array([[sx, 0, w / 2 - center[0] * sx], [0, sy, h / 2 - center[1] * sy]], np.float32)
        crop = cv2.warpAffine(image, mat, (w, h), flags=cv2.INTER_LINEAR)
        return crop, center, scale

    def __call__(self, image: np.ndarray, boxes: np.ndarray) -> np.ndarray:
        """Return keypoints (N, 26, 3): x, y in image pixels and a score."""
        if len(boxes) == 0:
            return np.zeros((0, len(HALPE26_NAMES), 3), np.float32)
        h, w = self.input_hw
        crops, centers, scales = [], [], []
        for box in boxes:
            crop, c, s = self._crop(image, box)
            rgb = crop[:, :, ::-1].astype(np.float32)
            crops.append(((rgb - MEAN) / STD).transpose(2, 0, 1))
            centers.append(c)
            scales.append(s)
        batch = np.ascontiguousarray(np.stack(crops), dtype=np.float32)
        simcc_x, simcc_y = self.session.run(None, {self.input_name: batch})
        out = []
        for i in range(len(boxes)):
            x_idx = simcc_x[i].argmax(1)
            y_idx = simcc_y[i].argmax(1)
            score = 0.5 * (simcc_x[i].max(1) + simcc_y[i].max(1))
            kx = x_idx / self.simcc_split
            ky = y_idx / self.simcc_split
            px = (kx / w - 0.5) * scales[i][0] + centers[i][0]
            py = (ky / h - 0.5) * scales[i][1] + centers[i][1]
            out.append(np.stack([px, py, score], 1))
        return np.asarray(out, np.float32)
