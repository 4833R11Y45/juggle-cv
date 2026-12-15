"""Download the images of the selected public datasets (no account needed).

  python download_images.py openimages   # images listed by prepare_openimages.py
  python download_images.py box2boxcam   # human-reviewed subsets of box2boxcam

Open Images: https://open-images-dataset.s3.amazonaws.com/<split>/<id>.jpg
(public bucket). Images with a non-zero EXIF rotation in the Open Images
metadata are skipped (boxes refer to the displayed orientation). Images are
stored with their longer side capped at 1280 px (boxes are normalised, so
this does not change the labels).

box2boxcam (CC BY 4.0, Hugging Face dataset
Totorotibo84/box2boxcam-football-ball-detection-dataset): only the subsets
labelled by human review are used: train/club_match, train/closeup,
train/pitch_session_1, val/club_match, test/heldout_match. The automatically
labelled subsets (auto_labelled with grey masks, pitch_session_2 unreviewed)
are excluded.
"""

from __future__ import annotations

import csv
import json
import sys
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

ROOT = Path.home() / "football_cv_data"
HF = "https://huggingface.co/datasets/Totorotibo84/box2boxcam-football-ball-detection-dataset/resolve/main/"
B2B_KEEP = {("train", "club_match"), ("train", "closeup"), ("train", "pitch_session_1"),
            ("val", "club_match"), ("test", "heldout_match")}


def fetch(url: str, dst: Path, cap: int | None = 1280) -> bool:
    if dst.exists():
        return True
    try:
        data = urllib.request.urlopen(url, timeout=60).read()
    except Exception:
        return False
    dst.parent.mkdir(parents=True, exist_ok=True)
    if cap is None or not dst.suffix == ".jpg":
        dst.write_bytes(data)
        return True
    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        return False
    s = cap / max(img.shape[:2])
    if s < 1:
        img = cv2.resize(img, (round(img.shape[1] * s), round(img.shape[0] * s)), interpolation=cv2.INTER_AREA)
    cv2.imwrite(str(dst), img, [cv2.IMWRITE_JPEG_QUALITY, 93])
    return True


def openimages() -> None:
    base = ROOT / "openimages"
    for split in ("train", "validation", "test"):
        recs = json.loads((base / f"openimages_{split}.json").read_text())
        recs = [r for r in recs if not r["rotation"]]
        with ThreadPoolExecutor(32) as ex:
            ok = list(ex.map(lambda r, split=split: fetch(r["url"], base / "images" / split / f"{r['id']}.jpg"), recs))
        kept = [r for r, o in zip(recs, ok) if o]
        (base / f"openimages_{split}_downloaded.json").write_text(json.dumps(kept))
        print(split, "requested", len(recs), "downloaded", len(kept))


def box2boxcam() -> None:
    base = ROOT / "raw/box2boxcam"
    rows = [r for r in csv.DictReader(open(base / "metadata.csv")) if (r["split"], r["origin"]) in B2B_KEEP]
    jobs = []
    for r in rows:
        img = r["file_name"]
        lab = img.replace("images/", "labels/").rsplit(".", 1)[0] + ".txt"
        jobs.append((HF + img, base / img, None))
        jobs.append((HF + lab, base / lab, None))
    import time
    ok = [False] * len(jobs)
    for attempt in range(6):  # Hugging Face rate-limits bursts (HTTP 429): retry the failures, fewer threads
        todo = [i for i, v in enumerate(ok) if not v]
        if not todo:
            break
        if attempt:
            time.sleep(30 * attempt)
        with ThreadPoolExecutor(16 if attempt == 0 else 4) as ex:
            for i, v in zip(todo, ex.map(lambda i: fetch(*jobs[i]), todo)):
                ok[i] = v
    print("box2boxcam files", len(jobs), "ok", sum(ok))
    if not all(ok):
        raise SystemExit("box2boxcam download incomplete")
    (base / "selected.json").write_text(json.dumps(rows))


if __name__ == "__main__":
    {"openimages": openimages, "box2boxcam": box2boxcam}[sys.argv[1]]()
