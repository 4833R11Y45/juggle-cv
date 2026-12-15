"""Build the YOLOX training/validation set and the public evaluation lists.

Output (~/football_cv_data/yolox_ds):
  annotations/train.json, annotations/val.json   COCO format, categories 1 person, 2 ball
  train/, val/                                    image symlinks + generated crops
  eval_public/{oi_val,oi_test,b2b_val,b2b_test}.json   evaluation lists (original labels only)

Training labels:
  Open Images train: Football -> ball; Person/Man/Woman/Boy/Girl -> person; plus
    teacher (COCO YOLOX-L) persons with score >= 0.7 that overlap no Open Images
    person box (IoU < 0.3).
  box2boxcam train (human-reviewed subsets): ball boxes from the dataset; persons
    from the teacher (score >= 0.5), since the dataset has no person labels.
  Ball-centred crops ("ROI crops"): for every training image with a ball, crops of
    side U(4, 10) x ball diameter (>= 96 px, jittered centre) are added as extra
    images (1 per Open Images image, 2 per box2boxcam image). The detector input
    up-samples them, which reproduces the pipeline's ROI second pass (a crop of
    5 ball diameters resized to the network input) and gives large-ball scale
    variety from the many small-ball sideline frames.
"""

from __future__ import annotations

import json
import os
import random
from pathlib import Path

import cv2
import numpy as np

ROOT = Path.home() / "football_cv_data"
OUT = Path(os.environ.get("FOOTBALL_DS_OUT", str(ROOT / "yolox_ds")))
SEED = 0


def iou1(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter + 1e-9)


def oi_items(split, pseudo=None):
    recs = json.loads((ROOT / f"openimages/openimages_{split}_downloaded.json").read_text())
    items = []
    for r in recs:
        p = ROOT / "openimages/images" / split / f"{r['id']}.jpg"
        h, w = cv2.imread(str(p)).shape[:2] if pseudo is None or str(p.relative_to(ROOT)) not in pseudo else pseudo[str(p.relative_to(ROOT))]["wh"][::-1]
        balls = [[b[1] * w, b[2] * h, b[3] * w, b[4] * h] for b in r["boxes"] if b[0] == 0]
        persons = [[b[1] * w, b[2] * h, b[3] * w, b[4] * h] for b in r["boxes"] if b[0] == 1]
        extra = []
        if pseudo is not None:
            for q in pseudo.get(str(p.relative_to(ROOT)), {}).get("person", []):
                if q[4] >= 0.7 and all(iou1(q, o) < 0.3 for o in persons):
                    extra.append(q[:4])
        items.append({"path": p, "w": w, "h": h, "ball": balls, "person": persons + extra,
                      "n_pseudo_person": len(extra), "src": f"oi_{split}", "id": r["id"]})
    return items


def b2b_items(split, pseudo=None):
    base = ROOT / "raw/box2boxcam"
    rows = [r for r in json.loads((base / "selected.json").read_text()) if r["split"] == split]
    items = []
    for r in rows:
        p = base / r["file_name"]
        lab = base / r["file_name"].replace("images/", "labels/").rsplit(".", 1)[0]
        lab = Path(str(lab) + ".txt")
        if not p.exists() or not lab.exists():
            continue
        w, h = int(r["width"]), int(r["height"])
        balls = []
        for line in lab.read_text().split("\n"):
            v = line.split()
            if len(v) == 5:
                cx, cy, bw, bh = (float(x) for x in v[1:])
                balls.append([(cx - bw / 2) * w, (cy - bh / 2) * h, (cx + bw / 2) * w, (cy + bh / 2) * h])
        persons = []
        if pseudo is not None:
            persons = [q[:4] for q in pseudo.get(str(p.relative_to(ROOT)), {}).get("person", []) if q[4] >= 0.5]
        items.append({"path": p, "w": w, "h": h, "ball": balls, "person": persons, "n_pseudo_person": len(persons),
                      "src": f"b2b_{split}_{r['origin']}", "id": Path(r["file_name"]).stem})
    return items


def make_crops(item, n, rng, crop_dir):
    out = []
    if not item["ball"]:
        return out
    img = None
    for k in range(n):
        b = item["ball"][rng.randrange(len(item["ball"]))]
        d = max(min(b[2] - b[0], b[3] - b[1]), 4)
        side = min(max(rng.uniform(4, 10) * d, 96), item["w"], item["h"])
        cx = (b[0] + b[2]) / 2 + rng.uniform(-0.3, 0.3) * side
        cy = (b[1] + b[3]) / 2 + rng.uniform(-0.3, 0.3) * side
        x0 = int(np.clip(cx - side / 2, 0, item["w"] - side))
        y0 = int(np.clip(cy - side / 2, 0, item["h"] - side))
        s = int(side)
        boxes = {}
        for cls in ("ball", "person"):
            boxes[cls] = []
            for q in item[cls]:
                c = [max(q[0], x0), max(q[1], y0), min(q[2], x0 + s), min(q[3], y0 + s)]
                if c[2] <= c[0] or c[3] <= c[1]:
                    continue
                if (c[2] - c[0]) * (c[3] - c[1]) < 0.5 * (q[2] - q[0]) * (q[3] - q[1]):
                    continue
                boxes[cls].append([c[0] - x0, c[1] - y0, c[2] - x0, c[3] - y0])
        if not boxes["ball"]:
            continue
        if img is None:
            img = cv2.imread(str(item["path"]))
            sy, sx = img.shape[0] / item["h"], img.shape[1] / item["w"]
            assert abs(sy - sx) < 0.02, item["path"]
        sc = img.shape[1] / item["w"]
        crop = img[int(y0 * sc):int((y0 + s) * sc), int(x0 * sc):int((x0 + s) * sc)]
        name = f"crop_{item['src']}_{item['id']}_{k}.jpg"
        cv2.imwrite(str(crop_dir / name), crop, [cv2.IMWRITE_JPEG_QUALITY, 93])
        f = crop.shape[1] / s
        out.append({"path": crop_dir / name, "w": crop.shape[1], "h": crop.shape[0],
                    "ball": [[v * f for v in q] for q in boxes["ball"]],
                    "person": [[v * f for v in q] for q in boxes["person"]], "src": "crop_" + item["src"],
                    "id": name, "is_crop": True})
    return out


def to_coco(items, img_dir):
    images, anns = [], []
    aid = 1
    for i, it in enumerate(items, 1):
        name = it["path"].name if it.get("is_crop") else f"{it['src']}__{it['path'].name}"
        link = img_dir / name
        if not it.get("is_crop") and not link.exists():
            os.symlink(it["path"], link)
        # image actually on disk may be smaller (Open Images capped at 1280): scale boxes
        h_disk, w_disk = cv2.imread(str(link)).shape[:2] if it.get("disk_wh") is None else it["disk_wh"][::-1]
        sx, sy = w_disk / it["w"], h_disk / it["h"]
        images.append({"id": i, "file_name": name, "width": w_disk, "height": h_disk})
        for cid, cls in ((1, "person"), (2, "ball")):
            for b in it[cls]:
                x1, y1, x2, y2 = b[0] * sx, b[1] * sy, b[2] * sx, b[3] * sy
                if x2 - x1 < 1 or y2 - y1 < 1:
                    continue
                anns.append({"id": aid, "image_id": i, "category_id": cid, "bbox": [x1, y1, x2 - x1, y2 - y1],
                             "area": (x2 - x1) * (y2 - y1), "iscrowd": 0})
                aid += 1
    return {"images": images, "annotations": anns,
            "categories": [{"id": 1, "name": "person"}, {"id": 2, "name": "ball"}]}


def main() -> None:
    rng = random.Random(SEED)
    pseudo = json.loads((ROOT / "pseudo_persons.json").read_text())
    for d in ("annotations", "train", "val", "eval_public"):
        (OUT / d).mkdir(parents=True, exist_ok=True)
    train = oi_items("train", pseudo) + b2b_items("train", pseudo)
    n_refined = 0
    if os.environ.get("FOOTBALL_BALL_REFINE") == "1":  # round 2 option: teacher-refined ball boxes (training only)
        ref = json.loads((ROOT / "ball_refine.json").read_text())
        for it in train:
            r = ref.get(str(it["path"].relative_to(ROOT)))
            if r and len(r) == len(it["ball"]):
                it["ball"] = [q if q is not None else b for q, b in zip(r, it["ball"])]
                n_refined += sum(q is not None for q in r)
    crops = []
    for it in train:
        crops += make_crops(it, 2 if it["src"].startswith("b2b") else 1, rng, OUT / "train")
    if os.environ.get("FOOTBALL_CLOSEUPS") == "1":  # round 2: truncated close-up person crops (closeups_and_refine.py)
        cl = json.loads((ROOT / "closeups.json").read_text())
        cl = random.Random(11).sample(cl, min(len(cl), int(os.environ.get("FOOTBALL_CLOSEUPS_N", "2500"))))
        for k, c in enumerate(cl):
            img = cv2.imread(str(ROOT / c["src_key"]))
            crop = img[c["y0"]:c["y0"] + c["h"], c["x0"]:c["x0"] + c["w"]]
            path = OUT / "train" / f"closeup_{k:05d}.jpg"
            cv2.imwrite(str(path), crop, [cv2.IMWRITE_JPEG_QUALITY, 93])
            crops.append({"path": path, "w": crop.shape[1], "h": crop.shape[0], "ball": c["ball"],
                          "person": c["person"], "src": "closeup_oi_train", "id": path.stem, "is_crop": True,
                          "disk_wh": [crop.shape[1], crop.shape[0]]})
    val = oi_items("validation") + b2b_items("val")
    tr = to_coco(train + crops, OUT / "train")
    va = to_coco(val, OUT / "val")
    (OUT / "annotations/train.json").write_text(json.dumps(tr))
    (OUT / "annotations/val.json").write_text(json.dumps(va))
    summary = {"train_images": len(tr["images"]), "train_full_images": len(train), "train_crops": len(crops),
               "train_ball_boxes": sum(a["category_id"] == 2 for a in tr["annotations"]),
               "train_person_boxes": sum(a["category_id"] == 1 for a in tr["annotations"]),
               "train_pseudo_person_boxes_full_images": sum(it["n_pseudo_person"] for it in train),
               "val_images": len(va["images"]), "ball_boxes_teacher_refined": n_refined,
               "val_ball_boxes": sum(a["category_id"] == 2 for a in va["annotations"]),
               "val_person_boxes": sum(a["category_id"] == 1 for a in va["annotations"]),
               "by_source": {}}
    for it in train + crops:
        s = summary["by_source"].setdefault(it["src"], {"images": 0, "ball": 0, "person": 0})
        s["images"] += 1
        s["ball"] += len(it["ball"])
        s["person"] += len(it["person"])
    # public evaluation lists, original labels only (b2b has no person labels -> None)
    for name, items in (("oi_val", oi_items("validation")), ("oi_test", oi_items("test")),
                        ("b2b_val", b2b_items("val")), ("b2b_test", b2b_items("test"))):
        lst = [{"path": str(it["path"]), "w": it["w"], "h": it["h"], "ball": it["ball"],
                "person": it["person"] if name.startswith("oi") else None} for it in items]
        (OUT / "eval_public" / f"{name}.json").write_text(json.dumps(lst))
        summary[f"eval_{name}"] = {"images": len(lst), "ball": sum(len(x["ball"]) for x in lst),
                                   "person": sum(len(x["person"]) for x in lst) if name.startswith("oi") else None}
    (OUT / "dataset_summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
