"""Contact sheets for reviewing ball/person boxes on the domain evaluation frames.

Each tile: left = whole frame (downscaled) with all ball candidates numbered
(c0 green, c1 yellow, c2 magenta, c3 cyan, c4 orange) and the person box
(blue); right = zoom around one box (the current label if present, else c0)
with that box drawn 1 px wide and a 10-px tick ruler on the border so the
box tightness can be judged.

Usage: python sheets.py --src proposals|labels --out DIR [--only file1,file2]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

COLS = [(0, 255, 0), (0, 255, 255), (255, 0, 255), (255, 255, 0), (0, 128, 255)]


def tile(img, ball_boxes, person_boxes, focus, title, oh=250, zs=250):
    H, W = img.shape[:2]
    s = oh / H
    ov = cv2.resize(img, (int(W * s), oh), interpolation=cv2.INTER_AREA)
    for pb in person_boxes:
        p = (np.array(pb) * s).astype(int)
        cv2.rectangle(ov, tuple(p[:2]), tuple(p[2:]), (255, 0, 0), 1)
    for i, b in enumerate(ball_boxes):
        p = (np.array(b) * s).astype(int)
        cv2.rectangle(ov, tuple(p[:2] - 2), tuple(p[2:] + 2), COLS[i % 5], 1)
        cv2.putText(ov, str(i), (int(p[2]) + 3, int(p[1]) + 8), cv2.FONT_HERSHEY_SIMPLEX, 0.4, COLS[i % 5], 1)
    zoom = np.zeros((zs, zs, 3), np.uint8)
    if focus is not None:
        x1, y1, x2, y2 = focus
        d = max(x2 - x1, y2 - y1, 12)
        side = max(2.2 * d, 40)
        cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
        zx0, zy0 = cx - side / 2, cy - side / 2
        k = zs / side
        M = np.array([[k, 0, -zx0 * k], [0, k, -zy0 * k]], np.float32)
        zoom = cv2.warpAffine(img, M, (zs, zs), flags=cv2.INTER_NEAREST if k > 3 else cv2.INTER_LINEAR,
                              borderValue=(40, 40, 40))
        q = [(x1 - zx0) * k, (y1 - zy0) * k, (x2 - zx0) * k, (y2 - zy0) * k]
        cv2.rectangle(zoom, (int(round(q[0])), int(round(q[1]))), (int(round(q[2])), int(round(q[3]))), (0, 0, 255), 1)
        # ruler ticks every 10 source pixels along the top/left
        for t in np.arange(np.ceil(zx0 / 10) * 10, zx0 + side, 10):
            u = int((t - zx0) * k)
            cv2.line(zoom, (u, 0), (u, 6 if t % 50 else 12), (255, 255, 255), 1)
        for t in np.arange(np.ceil(zy0 / 10) * 10, zy0 + side, 10):
            v = int((t - zy0) * k)
            cv2.line(zoom, (0, v), (6 if t % 50 else 12, v), (255, 255, 255), 1)
        cv2.putText(zoom, f"d={min(x2-x1, y2-y1):.0f} w={x2-x1:.0f} h={y2-y1:.0f}", (4, zs - 6),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
    t = np.concatenate([ov, zoom], 1)
    bar = np.zeros((18, t.shape[1], 3), np.uint8)
    cv2.putText(bar, title, (3, 13), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1)
    return np.concatenate([bar, t], 0)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=Path.home() / "football_cv_data/domain_eval")
    ap.add_argument("--src", default="proposals")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--only", default="")
    ap.add_argument("--per", type=int, default=20)
    ap.add_argument("--cols", type=int, default=4)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    index = json.loads((a.data / "frames_index.json").read_text())
    if a.src == "proposals":
        P = json.loads((a.data / "proposals.json").read_text())
    else:
        P = json.loads(Path(a.src).read_text())
    files = [it["file"] for it in index]
    if a.only:
        sel = set(a.only.split(","))
        files = [f for f in files if f in sel or str(files.index(f)) in sel]
    tiles = []
    for f in files:
        img = cv2.imread(str(a.data / "frames" / f))
        p = P[f]
        if a.src == "proposals":
            balls = [c["box"] for c in p["ball"]]
            persons = [c["box"] for c in p["person"][:2]]
            focus = balls[0] if balls else None
            sc = " ".join(f"{c['score']:.2f}{c['src'][0]}" for c in p["ball"])
        else:
            balls = [p["ball"]] if p.get("ball") else []
            persons = [p["person"]] if p.get("person") else []
            focus = p.get("ball")
            sc = ",".join(p.get("tags", []))
        idx = files.index(f) if not a.only else [it["file"] for it in index].index(f)
        tiles.append(tile(img, balls, persons, focus, f"#{idx} {f.split('mixkit-')[1][:28]}..{f[-9:-4]} {sc}"))
    # pad tiles to equal width
    W = max(t.shape[1] for t in tiles)
    tiles = [np.pad(t, ((0, 0), (0, W - t.shape[1]), (0, 0))) for t in tiles]
    for si in range(0, len(tiles), a.per):
        chunk = tiles[si:si + a.per]
        rows = []
        for ri in range(0, len(chunk), a.cols):
            r = chunk[ri:ri + a.cols]
            r += [np.zeros_like(chunk[0])] * (a.cols - len(r))
            rows.append(np.concatenate(r, 1))
        cv2.imwrite(str(a.out / f"sheet_{si // a.per:03d}.jpg"), np.concatenate(rows, 0), [cv2.IMWRITE_JPEG_QUALITY, 90])
    print("sheets", (len(tiles) + a.per - 1) // a.per)


if __name__ == "__main__":
    main()
