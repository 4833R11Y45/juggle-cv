"""Larger full-frame views (with a 100-px coordinate grid and all proposal
boxes numbered) for frames whose label needs a closer look, or zoomed crops
around given regions.

  python check_sheets.py --frames 46,91,... --out DIR          (full frames)
  python check_sheets.py --crops "46:900,100,1300,500;..." --out DIR  (regions)
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

COLS = [(0, 255, 0), (0, 255, 255), (255, 0, 255), (255, 255, 0), (0, 128, 255)]


def grid(img, step, x0=0, y0=0, k=1.0):
    h, w = img.shape[:2]
    for gx in range(int(np.ceil(x0 / step) * step), int(x0 + w / k), step):
        u = int((gx - x0) * k)
        cv2.line(img, (u, 0), (u, h), (90, 90, 90), 1)
        cv2.putText(img, str(gx), (u + 2, 12), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
    for gy in range(int(np.ceil(y0 / step) * step), int(y0 + h / k), step):
        v = int((gy - y0) * k)
        cv2.line(img, (0, v), (w, v), (90, 90, 90), 1)
        cv2.putText(img, str(gy), (2, v - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=Path.home() / "football_cv_data/domain_eval")
    ap.add_argument("--frames", default="")
    ap.add_argument("--crops", default="")
    ap.add_argument("--boxes", default="", help="json with extra boxes to draw: {idx: [[x1,y1,x2,y2],..]}")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--th", type=int, default=540)
    ap.add_argument("--cols", type=int, default=3)
    ap.add_argument("--per", type=int, default=6)
    ap.add_argument("--zs", type=int, default=420)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    index = json.loads((a.data / "frames_index.json").read_text())
    P = json.loads((a.data / "proposals.json").read_text())
    extra = json.loads(Path(a.boxes).read_text()) if a.boxes else {}
    tiles = []
    if a.frames:
        for i in [int(x) for x in a.frames.split(",")]:
            f = index[i]["file"]
            img = cv2.imread(str(a.data / "frames" / f))
            for j, c in enumerate(P[f]["ball"]):
                b = np.array(c["box"]).astype(int)
                cv2.rectangle(img, tuple(b[:2] - 3), tuple(b[2:] + 3), COLS[j % 5], 2)
                cv2.putText(img, str(j), (b[2] + 4, b[1] + 14), cv2.FONT_HERSHEY_SIMPLEX, 1.0, COLS[j % 5], 2)
            for b in extra.get(str(i), []):
                b = np.array(b).astype(int)
                cv2.rectangle(img, tuple(b[:2]), tuple(b[2:]), (0, 0, 255), 2)
            k = a.th / img.shape[0]
            t = cv2.resize(img, (int(img.shape[1] * k), a.th), interpolation=cv2.INTER_AREA)
            grid(t, 100, 0, 0, k)
            bar = np.zeros((20, t.shape[1], 3), np.uint8)
            cv2.putText(bar, f"#{i} {f[:60]}", (3, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            tiles.append(np.concatenate([bar, t], 0))
    if a.crops:
        for spec in a.crops.split(";"):
            i, r = spec.split(":")
            i = int(i)
            x1, y1, x2, y2 = [float(v) for v in r.split(",")]
            f = index[i]["file"]
            img = cv2.imread(str(a.data / "frames" / f))
            side = max(x2 - x1, y2 - y1)
            k = a.zs / side
            M = np.array([[k, 0, -x1 * k], [0, k, -y1 * k]], np.float32)
            z = cv2.warpAffine(img, M, (a.zs, a.zs), flags=cv2.INTER_LINEAR, borderValue=(40, 40, 40))
            for b in extra.get(str(i), []):
                q = [(b[0] - x1) * k, (b[1] - y1) * k, (b[2] - x1) * k, (b[3] - y1) * k]
                cv2.rectangle(z, (int(round(q[0])), int(round(q[1]))), (int(round(q[2])), int(round(q[3]))), (0, 0, 255), 1)
            step = 10 if side <= 200 else 20 if side <= 400 else 50
            grid(z, step, x1, y1, k)
            bar = np.zeros((20, a.zs, 3), np.uint8)
            cv2.putText(bar, f"#{i} [{x1:.0f},{y1:.0f}] s={side:.0f}", (3, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
            tiles.append(np.concatenate([bar, z], 0))
    H = max(t.shape[0] for t in tiles)
    W = max(t.shape[1] for t in tiles)
    tiles = [np.pad(t, ((0, H - t.shape[0]), (0, W - t.shape[1]), (0, 0))) for t in tiles]
    for si in range(0, len(tiles), a.per):
        chunk = tiles[si:si + a.per]
        rows = []
        for ri in range(0, len(chunk), a.cols):
            r = chunk[ri:ri + a.cols]
            r += [np.zeros_like(chunk[0])] * (a.cols - len(r))
            rows.append(np.concatenate(r, 1))
        cv2.imwrite(str(a.out / f"check_{si // a.per:03d}.jpg"), np.concatenate(rows, 0), [cv2.IMWRITE_JPEG_QUALITY, 88])
    print(len(tiles), "tiles")


if __name__ == "__main__":
    main()
