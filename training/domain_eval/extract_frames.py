"""Regenerate the domain-evaluation frames from the ten usable clips.

The frames themselves are derived from third-party (Mixkit) footage and are not
redistributed; this script rebuilds them bit-exactly from the source clips by
reading every frame sequentially (no seeking, so the frame index is exact) and
saving the selected ones as lossless PNG.

Selection: for each clip, N frames at evenly spaced positions with a random
jitter of up to +-40 % of the spacing (seed fixed), i.e. a time-stratified
sample that does not depend on any detector output (so it is not biased for
or against the baseline detector).

Usage:
  python training/domain_eval/extract_frames.py --out ~/football_cv_data/domain_eval/frames
  (writes <out>/<clip_stem>__<frame:05d>.png and <out>/../frames_index.json)
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
CLIPS = {
    "original": [
        "Raw_video/mixkit-juggling-the-ball-42541-full-hd.mp4",
        "Raw_video/mixkit-practicing-ball-juggling-on-a-soccer-field-42524-full-hd.mp4",
        "Raw_video/mixkit-soccer-player-juggling-the-ball-with-great-skill-43490-full-hd.mp4",
        "Raw_video/mixkit-talented-soccer-player-juggling-the-ball-42540-full-hd.mp4",
        "Raw_video/mixkit-very-experienced-soccer-player-skillfully-juggling-the-ball-43487-full-hd.mp4",
    ],
    "holdout": [
        "Raw_video/holdout/mixkit-42537-woman-white-top-concrete-wall.mp4",
        "Raw_video/holdout/mixkit-42544-seated-freestyle-white-tee-turf.mp4",
        "Raw_video/holdout/mixkit-43501-garage-seated-freestyle-green-shirt.mp4",
        "Raw_video/holdout/mixkit-43511-garage-wide-shot-dark-shirt.mp4",
        "Raw_video/holdout/mixkit-43513-garage-red-shirt-fullbody.mp4",
    ],
}


def select(n_total: int, n: int, rng: np.random.Generator) -> list[int]:
    spacing = n_total / n
    centres = (np.arange(n) + 0.5) * spacing
    jit = rng.uniform(-0.4, 0.4, n) * spacing
    idx = np.clip(np.round(centres + jit), 0, n_total - 1).astype(int)
    return sorted(set(idx.tolist()))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path.home() / "football_cv_data/domain_eval/frames")
    ap.add_argument("--per-clip", type=int, default=46)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(a.seed)
    index = []
    for group, clips in CLIPS.items():
        for rel in clips:
            path = ROOT / rel
            cap = cv2.VideoCapture(str(path))
            n_total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            wanted = set(select(n_total, a.per_clip, rng))
            i = 0
            while True:
                ok, img = cap.read()
                if not ok:
                    break
                if i in wanted:
                    name = f"{path.stem}__{i:05d}.png"
                    cv2.imwrite(str(a.out / name), img)
                    index.append({"file": name, "clip": path.stem, "group": group, "frame": i,
                                  "width": img.shape[1], "height": img.shape[0]})
                i += 1
            cap.release()
            print(path.stem, "frames read", i, "selected", len(wanted))
    (a.out.parent / "frames_index.json").write_text(json.dumps(index, indent=1))
    print("total", len(index))


if __name__ == "__main__":
    main()
