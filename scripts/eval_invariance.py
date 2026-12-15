#!/usr/bin/env python
"""Real-video invariance evaluation.

For each source clip, ffmpeg creates variants that change the container,
codec, resolution, orientation metadata, frame timing or start time but not
the motion. The unchanged pipeline (default settings, default ball) runs on
every variant and the touch events are compared with those of the original:

* touch-count difference,
* touch-time differences of matched touches (ms, mean and max),
* body-part label agreement of matched touches,
* apex-height differences of flights matched by launch time.

Frame-rate variants are made with ffmpeg's ``fps`` filter, which drops (12 fps)
or duplicates (30, 60 fps) frames without changing the speed of motion.

Usage:
    python scripts/eval_invariance.py Raw_video/clipA.mp4 Raw_video/clipB.mp4 --out outputs/invariance
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from juggle_cv.config import load_config
from juggle_cv.pipeline import analyze_video

SHORT_SIDE = "if(gt(iw,ih),-2,{s})':'if(gt(iw,ih),{s},-2)"


def variants(src: Path) -> dict[str, list[list[str]]]:
    """name -> list of ffmpeg argument lists (run in order; {in}/{tmp}/{out} substituted)."""
    x264 = ["-c:v", "libx264", "-crf", "18", "-preset", "fast", "-pix_fmt", "yuv420p"]
    return {
        "fps12": [["-i", "{in}", "-vf", "fps=12", *x264, "{out}.mp4"]],
        "fps30_dup": [["-i", "{in}", "-vf", "fps=30", *x264, "{out}.mp4"]],
        "fps60_dup": [["-i", "{in}", "-vf", "fps=60", *x264, "{out}.mp4"]],
        # Drop 2 of every 7 frames and keep the original timestamps: variable frame rate.
        "vfr": [
            [
                "-i",
                "{in}",
                "-vf",
                "select='not(eq(mod(n\\,7)\\,2)+eq(mod(n\\,7)\\,5))'",
                "-vsync",
                "vfr",
                *x264,
                "{out}.mp4",
            ]
        ],  # fmt: skip
        "720p": [["-i", "{in}", "-vf", "scale='" + SHORT_SIDE.format(s=720) + "'", *x264, "{out}.mp4"]],
        "480p": [["-i", "{in}", "-vf", "scale='" + SHORT_SIDE.format(s=480) + "'", *x264, "{out}.mp4"]],
        # Pixels rotated 90 deg clockwise, display matrix rotates them back: a phone-style file.
        "rotated_meta": [
            ["-i", "{in}", "-vf", "transpose=1", *x264, "{tmp}.mp4"],
            ["-i", "{tmp}.mp4", "-c", "copy", "-metadata:s:v:0", "rotate=90", "{out}.mp4"],
        ],
        "hevc_10bit": [
            [
                "-i",
                "{in}",
                "-c:v",
                "libx265",
                "-crf",
                "20",
                "-preset",
                "fast",
                "-pix_fmt",
                "yuv420p10le",
                "-x265-params",
                "log-level=error",
                "{out}.mp4",
            ]
        ],  # fmt: skip
        "vp9_webm": [
            [
                "-i",
                "{in}",
                "-c:v",
                "libvpx-vp9",
                "-crf",
                "30",
                "-b:v",
                "0",
                "-deadline",
                "realtime",
                "-cpu-used",
                "8",
                "-row-mt",
                "1",
                "{out}.webm",
            ]
        ],  # fmt: skip
        "start_offset_3s": [["-i", "{in}", "-c", "copy", "-output_ts_offset", "3", "{out}.mp4"]],
    }


def make_variant(src: Path, name: str, steps: list[list[str]], vdir: Path) -> Path:
    stem = vdir / f"{src.stem}__{name}"
    tmp = vdir / f"{src.stem}__{name}__tmp"
    ext = Path(steps[-1][-1]).suffix
    out = stem.with_suffix(ext)
    if out.exists():
        return out
    for step in steps:
        args = [a.replace("{in}", str(src)).replace("{tmp}", str(tmp)).replace("{out}", str(stem)) for a in step]
        subprocess.run(["ffmpeg", "-v", "error", "-y", *args], check=True)
    for p in vdir.glob(f"{tmp.name}*"):
        p.unlink()
    return out


def match_touches(ref: list[dict], var: list[dict], tol: float) -> list[tuple[dict, dict]]:
    pairs, used = [], set()
    for r in ref:
        best = min(((abs(v["t"] - r["t"]), i) for i, v in enumerate(var) if i not in used), default=None)
        if best is not None and best[0] <= tol:
            used.add(best[1])
            pairs.append((r, var[best[1]]))
    return pairs


def compare(ref: dict, var: dict, tol: float) -> dict:
    rt, vt = ref["touches"], var["touches"]
    pairs = match_touches(rt, vt, tol)
    dts = np.array([abs(v["t"] - r["t"]) for r, v in pairs]) * 1000
    agree = [r["body_part"] == v["body_part"] for r, v in pairs]
    rf = [f for f in ref["flights"] if f["apex_height_m"] is not None and f["t_start"] is not None]
    vf = [f for f in var["flights"] if f["apex_height_m"] is not None and f["t_start"] is not None]
    hd = []
    for f in rf:
        best = min(vf, key=lambda g: abs(g["t_start"] - f["t_start"]), default=None)
        if best is not None and abs(best["t_start"] - f["t_start"]) <= tol:
            hd.append(abs(best["apex_height_m"] - f["apex_height_m"]))
    return {
        "touches_ref": len(rt),
        "touches_var": len(vt),
        "count_diff": len(vt) - len(rt),
        "matched": len(pairs),
        "dt_mean_ms": round(float(dts.mean()), 1) if len(dts) else None,
        "dt_max_ms": round(float(dts.max()), 1) if len(dts) else None,
        "label_agreement": round(float(np.mean(agree)), 3) if agree else None,
        "height_abs_diff_median_m": round(float(np.median(hd)), 3) if hd else None,
        "height_abs_diff_max_m": round(float(np.max(hd)), 3) if hd else None,
        "status": var["status"],
        "k_ref": ref["scale"]["slowmo_factor_k"],
        "k_var": var["scale"]["slowmo_factor_k"],
        "duplicates": var["detection"]["duplicate_frames"],
        "frames": var["frames"],
        "adequate_fps": var["frame_rate_adequacy"]["adequate"],
        "warnings": var["warnings"],
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("videos", nargs="+")
    ap.add_argument("--out", default="outputs/invariance")
    ap.add_argument("--only", default=None, help="comma-separated variant names")
    ap.add_argument("--match-tol", type=float, default=0.1, help="touch matching tolerance, seconds")
    args = ap.parse_args()
    if shutil.which("ffmpeg") is None:
        print("ffmpeg not found", file=sys.stderr)
        return 1
    out = Path(args.out)
    vdir = out / "variants"
    vdir.mkdir(parents=True, exist_ok=True)
    cfg = load_config()
    engine = None
    results = {}
    for v in args.videos:
        src = Path(v)
        ref_res, engine = analyze_video(src, out / "runs", cfg, None, engine, render=False, verbose=False)
        ref = ref_res.to_dict()
        rows = {}
        for name, steps in variants(src).items():
            if args.only and name not in args.only.split(","):
                continue
            t0 = time.perf_counter()
            path = make_variant(src, name, steps, vdir)
            res, engine = analyze_video(path, out / "runs", cfg, None, engine, render=False, verbose=False)
            rows[name] = compare(ref, res.to_dict(), args.match_tol)
            rows[name]["seconds"] = round(time.perf_counter() - t0, 1)
            r = rows[name]
            print(
                f"{src.stem[-12:]:>12} {name:<16} touches {r['touches_ref']:>3}->{r['touches_var']:<3} "
                f"matched {r['matched']:>3} dt mean/max {r['dt_mean_ms']}/{r['dt_max_ms']} ms "
                f"labels {r['label_agreement']} dh med/max {r['height_abs_diff_median_m']}/"
                f"{r['height_abs_diff_max_m']} m k {r['k_ref']}->{r['k_var']} dups {r['duplicates']} "
                f"[{r['status']}{'' if r['adequate_fps'] else ', fps inadequate'}]",
                flush=True,
            )
        results[src.name] = {"reference": {"touches": len(ref["touches"]), "k": ref["scale"]["slowmo_factor_k"]},
                             "variants": rows}  # fmt: skip
    (out / "invariance.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
