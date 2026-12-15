#!/usr/bin/env python
"""Fetch the ONNX models and verify their SHA-256 pins.

Upstream models (Apache-2.0), from pinned URLs:
  * YOLOX-Tiny/S/M/L, COCO-80 (person = class 0, sports ball = class 32), ONNX
    exports from the official Megvii-BaseDetection/YOLOX release 0.1.1rc0.
  * RTMPose-m, body7 Halpe-26 (body + feet keypoints), 256x192, ONNX export
    from the OpenMMLab RTMPose model zoo (mmdeploy SDK zip).

Project models (fine-tuned 2-class person/ball YOLOX, see the model card,
and the RTMPose-s export): these have no public URL. They are copied from a
local folder or fetched from a base URL given with --from (for example the
folder training/export, or the URL of a release that holds the files under
these names). Without --from they are skipped.

The checksums were computed from the files used while building this project.
A mismatch means the file changed: the script stops.
"""

from __future__ import annotations

import argparse
import hashlib
import shutil
import sys
import urllib.request
import zipfile
from pathlib import Path

YOLOX = "https://github.com/Megvii-BaseDetection/YOLOX/releases/download/0.1.1rc0/{}.onnx"
RTMPOSE_ZIP = (
    "https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/onnx_sdk/"
    "rtmpose-m_simcc-body7_pt-body7-halpe26_700e-256x192-4d3e73dd_20230605.zip"
)

MODELS = {
    "yolox_tiny.onnx": (YOLOX.format("yolox_tiny"), "427cc366d34e27ff7a03e2899b5e3671425c262ea2291f88bb942bc1cc70b0f7"),
    "yolox_s.onnx": (YOLOX.format("yolox_s"), "c5c2d13e59ae883e6af3b45daea64af4833a4951c92d116ec270d9ddbe998063"),
    "yolox_m.onnx": (YOLOX.format("yolox_m"), "21ff6cfdeb53b013bac2249599e55f00bff3cfdfdab37ed7a4620818c1d15b3f"),
    "yolox_l.onnx": (YOLOX.format("yolox_l"), "7860ae79de6c89a3c1eb72ae9a2756c0ccfbe04b7791bb5880afabd97855a411"),
}
RTMPOSE = {
    "zip_sha256": "55b81170e236040b59fc792ad0a8315301ac4c079a3bdb1095d838aad3088d18",
    "member_suffix": "end2end.onnx",
    "target": "rtmpose_m_halpe26_256x192.onnx",
    "sha256": "26f3a19e61304a600dfb82d1001d41d24343b89fc70a33ffc84657e0b0bf2ecf",
}
DEFAULT = ["yolox_m.onnx", RTMPOSE["target"]]
# Project models: file name -> (path inside the training/export folder, SHA-256).
# A release URL holds them at its top level under the file name.
PROJECT = {
    "football_yolox_s_box2_latest_640_fp16.onnx": (
        "football_yolox_s_box2_latest_640_fp16.onnx",
        "e73e6f2f9a1668db61d95bf4b443aaf93d3df2adf32a4fd04768053d0ef49735",
    ),
    "football_yolox_tiny_box2_latest_416_int8.onnx": (
        "football_yolox_tiny_box2_latest_416_int8.onnx",
        "248ed5c931beef2d012f1b74b2b6d2f3058b31750fd47d979a8dbcce198fd08e",
    ),
    "rtmpose_s_halpe26_256x192.onnx": (
        "pose/rtmpose_s_halpe26_256x192.onnx",
        "85c5d669aa0b0c7969799ea9e0620d3b8c1d3c2b6878243e98a1ef8351457986",
    ),
}
# Every pinned file, for tests and for checking a models folder.
PINS = {
    **{k: v[1] for k, v in MODELS.items()},
    RTMPOSE["target"]: RTMPOSE["sha256"],
    **{k: v[1] for k, v in PROJECT.items()},
}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def fetch(url: str, dest: Path) -> None:
    print(f"downloading {url}")
    tmp = dest.with_suffix(dest.suffix + ".part")
    with urllib.request.urlopen(url) as r, open(tmp, "wb") as fh:  # noqa: S310 - pinned https URLs
        shutil.copyfileobj(r, fh)
    tmp.replace(dest)


def ensure(path: Path, url: str, digest: str) -> None:
    if path.exists() and sha256(path) == digest:
        print(f"ok        {path.name}")
        return
    if Path(url).exists():  # a local source file
        shutil.copyfile(url, path)
    else:
        fetch(url, path)
    got = sha256(path)
    if got != digest:
        path.unlink()
        sys.exit(f"SHA-256 mismatch for {path.name}: expected {digest}, got {got}")
    print(f"verified  {path.name}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir", default="models")
    ap.add_argument("--all", action="store_true", help="also fetch yolox_tiny, yolox_s and yolox_l")
    ap.add_argument("--from", dest="source", default=None,
                    help="local folder or base URL holding the project models (e.g. training/export)")  # fmt: skip
    args = ap.parse_args()
    d = Path(args.dir)
    d.mkdir(parents=True, exist_ok=True)
    wanted = list(MODELS) + [RTMPOSE["target"]] if args.all else DEFAULT
    for name in wanted:
        if name in MODELS:
            ensure(d / name, *MODELS[name])
    if args.source:
        for name, (rel, digest) in PROJECT.items():
            if Path(args.source).exists():  # a local folder: the file at the top level or at its export path
                flat = Path(args.source) / name
                src = str(flat if flat.exists() else Path(args.source) / rel)
            else:  # a release: the files at the top level of the base URL
                src = f"{args.source.rstrip('/')}/{name}"
            ensure(d / name, src, digest)
    else:
        print("project models skipped (pass --from FOLDER_OR_URL to fetch them)")
    target = d / RTMPOSE["target"]
    if target.exists() and sha256(target) == RTMPOSE["sha256"]:
        print(f"ok        {target.name}")
        return 0
    zpath = d / "rtmpose_halpe26.zip"
    ensure(zpath, RTMPOSE_ZIP, RTMPOSE["zip_sha256"])
    with zipfile.ZipFile(zpath) as z:
        member = next(n for n in z.namelist() if n.endswith(RTMPOSE["member_suffix"]))
        with z.open(member) as src, open(target, "wb") as dst:
            shutil.copyfileobj(src, dst)
    if sha256(target) != RTMPOSE["sha256"]:
        target.unlink()
        sys.exit("SHA-256 mismatch for the extracted RTMPose model")
    zpath.unlink()
    print(f"verified  {target.name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
