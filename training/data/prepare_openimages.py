"""Select the Open Images V7 subset used for training/validation.

Source: https://storage.googleapis.com/openimages/web/index.html (boxes CC BY 4.0
by Google; images listed by Open Images as CC BY 2.0, per-image author/URL in
the image metadata CSVs). Downloaded files (see download_openimages.sh):
  oidv6-train-annotations-bbox.csv, validation-annotations-bbox.csv,
  test-annotations-bbox.csv, *-images-*with-rotation.csv, oidv7-class-descriptions-boxable.csv

Selection:
  * images with at least one `Football` (/m/01226z) box, any split;
  * drop images where any Football or person box is IsGroupOf or IsDepiction
    (group boxes cover several objects; depictions are drawings/prints);
  * keep only images whose licence is CC BY 2.0 (checked per image);
  * classes: ball = Football; person = Person|Man|Woman|Boy|Girl.
Writes <out>/openimages_<split>.json (list of {id, url, author, title, license,
boxes:[[cls,x1n,y1n,x2n,y2n,occluded,truncated]]}) and prints counts.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

BALL = "/m/01226z"
PERSON = {"/m/01g317", "/m/04yx4", "/m/03bt1vf", "/m/01bl7v", "/m/05r655"}
CCBY2 = "https://creativecommons.org/licenses/by/2.0/"


def load_boxes(path: Path) -> pd.DataFrame:
    cols = ["ImageID", "LabelName", "XMin", "XMax", "YMin", "YMax", "IsOccluded", "IsTruncated",
            "IsGroupOf", "IsDepiction"]
    keep = []
    for ch in pd.read_csv(path, usecols=cols, chunksize=2_000_000):
        keep.append(ch[ch.LabelName.isin(PERSON | {BALL})])
    return pd.concat(keep)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", type=Path, default=Path.home() / "football_cv_data/raw/openimages")
    ap.add_argument("--out", type=Path, default=Path.home() / "football_cv_data/openimages")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    splits = {
        "train": ("oidv6-train-annotations-bbox.csv", "train-images-boxable-with-rotation.csv"),
        "validation": ("validation-annotations-bbox.csv", "validation-images-with-rotation.csv"),
        "test": ("test-annotations-bbox.csv", "test-images-with-rotation.csv"),
    }
    summary = {}
    for split, (bf, mf) in splits.items():
        df = load_boxes(a.raw / bf)
        ball_imgs = set(df.loc[df.LabelName == BALL, "ImageID"])
        df = df[df.ImageID.isin(ball_imgs)]
        bad = set(df.loc[(df.IsGroupOf == 1) | (df.IsDepiction == 1), "ImageID"])
        meta = pd.read_csv(a.raw / mf)
        meta = meta[meta.ImageID.isin(ball_imgs)]
        lic_counts = meta.License.value_counts().to_dict()
        ok = set(meta.loc[meta.License == CCBY2, "ImageID"]) - bad
        meta = meta.set_index("ImageID")
        recs = []
        for iid, g in df[df.ImageID.isin(ok)].groupby("ImageID"):
            m = meta.loc[iid]
            boxes = [[0 if r.LabelName == BALL else 1, r.XMin, r.YMin, r.XMax, r.YMax, int(r.IsOccluded), int(r.IsTruncated)]
                     for r in g.itertuples()]
            recs.append({"id": iid, "split": split, "url": f"https://open-images-dataset.s3.amazonaws.com/{split}/{iid}.jpg",
                         "original_url": m.OriginalURL, "author": m.Author, "author_profile": m.AuthorProfileURL,
                         "title": m.Title, "license": m.License, "rotation": None if pd.isna(m.Rotation) else float(m.Rotation),
                         "boxes": boxes})
        (a.out / f"openimages_{split}.json").write_text(json.dumps(recs))
        nb = sum(sum(b[0] == 0 for b in r["boxes"]) for r in recs)
        npb = sum(sum(b[0] == 1 for b in r["boxes"]) for r in recs)
        summary[split] = {"images_with_football": len(ball_imgs), "dropped_group_or_depiction": len(bad),
                          "licence_counts": lic_counts, "kept_images": len(recs), "ball_boxes": nb, "person_boxes": npb}
        print(split, summary[split])
    (a.out / "openimages_summary.json").write_text(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
