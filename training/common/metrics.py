"""Detection metrics shared by the evaluation scripts (no external deps).

AP follows the COCO definition: greedy matching in descending score order,
101-point interpolated precision, AP50-95 = mean over IoU 0.50:0.05:0.95.
Ignore regions: a detection that is not matched to a ground-truth box and
whose intersection-over-detection-area with an ignore box is >= 0.5 is
removed (counts neither as TP nor FP), like COCO crowd regions.
"""

from __future__ import annotations

import numpy as np


def iou(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """a: (N,4), b: (M,4) -> (N,M)."""
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = (x2 - x1).clip(0) * (y2 - y1).clip(0)
    aa = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    ab = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / (aa[:, None] + ab[None, :] - inter + 1e-9)


def ioa(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Intersection over area of a."""
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = (x2 - x1).clip(0) * (y2 - y1).clip(0)
    aa = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    return inter / (aa[:, None] + 1e-9)


def match_image(det_boxes, det_scores, gt_boxes, ign_boxes, thr):
    """Returns (tp flags, kept mask) for detections sorted by score desc."""
    order = np.argsort(-det_scores)
    det_boxes, det_scores = det_boxes[order], det_scores[order]
    ious = iou(det_boxes, gt_boxes)
    used = np.zeros(len(gt_boxes), bool)
    tp = np.zeros(len(det_boxes), bool)
    keep = np.ones(len(det_boxes), bool)
    ia = ioa(det_boxes, ign_boxes) if len(ign_boxes) else np.zeros((len(det_boxes), 0))
    for i in range(len(det_boxes)):
        best, bj = thr, -1
        for j in range(len(gt_boxes)):
            if not used[j] and ious[i, j] >= best:
                best, bj = ious[i, j], j
        if bj >= 0:
            used[bj] = True
            tp[i] = True
        elif ia.shape[1] and ia[i].max() >= 0.5:
            keep[i] = False
    return det_scores[keep], tp[keep]


def average_precision(images, thr: float) -> float:
    """images: list of (det_boxes, det_scores, gt_boxes, ign_boxes)."""
    scores, tps, n_gt = [], [], 0
    for db, ds, gb, ib in images:
        s, t = match_image(np.asarray(db, np.float64).reshape(-1, 4), np.asarray(ds, np.float64),
                           np.asarray(gb, np.float64).reshape(-1, 4), np.asarray(ib, np.float64).reshape(-1, 4), thr)
        scores.append(s)
        tps.append(t)
        n_gt += len(gb)
    if n_gt == 0:
        return float("nan")
    s = np.concatenate(scores)
    t = np.concatenate(tps)
    o = np.argsort(-s, kind="mergesort")
    t = t[o]
    ctp = np.cumsum(t)
    cfp = np.cumsum(~t)
    rec = ctp / n_gt
    prec = ctp / np.maximum(ctp + cfp, 1e-9)
    for i in range(len(prec) - 2, -1, -1):
        prec[i] = max(prec[i], prec[i + 1])
    rs = np.linspace(0, 1, 101)
    q = np.zeros(101)
    idx = np.searchsorted(rec, rs, side="left")
    for k, ii in enumerate(idx):
        q[k] = prec[ii] if ii < len(prec) else 0.0
    return float(q.mean())


def ap_suite(images) -> dict:
    aps = [average_precision(images, t) for t in np.arange(0.5, 0.96, 0.05)]
    return {"AP50": aps[0], "AP75": aps[5], "AP50_95": float(np.mean(aps))}


def ball_diameter(box, W, H, border_frac=0.02):
    """Pipeline rule (tracking.ball_circle): min side, or the uncut side when
    the box touches one border; None when cut on both axes."""
    x0, y0, x1, y1 = box
    w, h = x1 - x0, y1 - y0
    tol = border_frac * max(w, h)
    cx = x0 <= tol or x1 >= W - tol
    cy = y0 <= tol or y1 >= H - tol
    if cx and cy:
        return None
    if cx:
        return h
    if cy:
        return w
    return min(w, h)
