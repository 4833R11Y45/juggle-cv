"""Command line interface: ``juggle-cv analyze|batch|probe|benchmark|still|plot|review``."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

from .balls import BallSpec, resolve_ball
from .cache import resolve_relative
from .config import load_config


def _common(p: argparse.ArgumentParser) -> None:
    p.add_argument("--out", default="outputs", help="output root folder (default: outputs)")
    p.add_argument("--config", default=None, help="YAML file overriding configs/default.yaml values")
    p.add_argument("--profile", default="accurate",
                   help="accurate (default), pretrained, finetuned_s, mobile, mobile_split")  # fmt: skip
    p.add_argument("--device", choices=["auto", "cuda", "cpu"], default=None)
    p.add_argument("--threads", type=int, default=None, help="ONNX Runtime threads (emulate a smaller CPU)")
    p.add_argument("--detector", default=None, help="detector ONNX file stem in the model folder (e.g. yolox_s)")
    p.add_argument("--models", default=None, help="folder with the ONNX models (default: models/ or $JUGGLE_CV_MODELS)")
    p.add_argument("--ball", default=None, help="ball name from the registry (default: built-in FIFA size 5)")
    p.add_argument("--ball-diameter", type=float, default=None,
                   help="ball diameter in metres, overrides --ball (e.g. 0.2196)")  # fmt: skip
    p.add_argument("--force", action="store_true", help="re-run inference even if a cache exists")
    p.add_argument("--no-video", action="store_true", help="skip rendering the overlay video")


def _cfg(args: argparse.Namespace):
    cfg = load_config(args.config, getattr(args, "profile", None))
    if args.device:
        cfg.models.device = args.device
    if getattr(args, "threads", None) is not None:
        cfg.models.threads = args.threads
    if args.detector:
        cfg.models.detector = args.detector
    if getattr(args, "models", None):
        cfg.models.model_dir = args.models
    return cfg


def _ball(args: argparse.Namespace, cfg) -> BallSpec:
    if args.ball_diameter:
        return BallSpec.from_diameter(args.ball_diameter)
    return resolve_ball(args.ball, resolve_relative(cfg.ball_registry))


def _summary(res) -> str:
    parts = ", ".join(f"{k}={v}" for k, v in sorted(res.counts.items(), key=lambda kv: -kv[1]))
    k = res.scale.get("slowmo_factor_k")
    warn = "".join(f"\n  WARNING: {w}" for w in res.warnings)
    return (
        f"{Path(res.video).name} [{res.status}]: {res.total_touches} touches ({parts}); bounces={res.bounces}; "
        f"ball associated in {res.detection['associated_rate']:.0%} of frames; "
        f"scale ratio={res.scale.get('scale_agreement_ratio')}; k={k}{warn}"
    )


def cmd_analyze(args: argparse.Namespace) -> int:
    from .pipeline import analyze_video

    cfg = _cfg(args)
    video = Path(args.video)
    res, _ = analyze_video(video, args.out, cfg, _ball(args, cfg), None, args.force, not args.no_video)
    print(_summary(res))
    return 0


def cmd_batch(args: argparse.Namespace) -> int:
    from .pipeline import analyze_video, find_videos

    cfg = _cfg(args)
    engine = None
    rows = []
    for video in find_videos(args.folder):
        res, engine = analyze_video(video, args.out, cfg, _ball(args, cfg), engine, args.force, not args.no_video)
        print(_summary(res))
        rows.append({"video": video.name, "status": res.status, "touches": res.total_touches,
                     "counts": res.counts, "bounces": res.bounces, "detection": res.detection,
                     "scale": res.scale, "warnings": res.warnings})  # fmt: skip
    Path(args.out).mkdir(parents=True, exist_ok=True)
    with open(Path(args.out) / "batch_summary.json", "w", encoding="utf-8") as fh:
        json.dump(rows, fh, indent=2)
    return 0


def cmd_benchmark(args: argparse.Namespace) -> int:
    from .benchmark import run_benchmark

    cfg = _cfg(args)
    report = run_benchmark(args.video, cfg, args.frames, args.devices.split(","))
    print(json.dumps(report, indent=2))
    if args.json:
        Path(args.json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json).write_text(json.dumps(report, indent=2), encoding="utf-8")
    return 0


def _cached(args: argparse.Namespace):
    from .analysis import analyse
    from .cache import inference_key, key_difference
    from .inference import FrameData
    from .pipeline import cache_path, output_dir_for

    cfg = _cfg(args)
    video = Path(args.video)
    path = cache_path(output_dir_for(video, args.out), cfg)
    if not path.exists():
        raise SystemExit(f"no cached inference at {path}; run `juggle-cv analyze {video}` first")
    fd = FrameData.load(path)
    key = inference_key(video, cfg)
    if fd.key.get("hash") != key["hash"]:
        raise SystemExit(f"cache {path} does not match this input ({key_difference(fd.key, key)}); "
                         f"run `juggle-cv analyze {video}` again")  # fmt: skip
    return cfg, video, fd, analyse(fd, _ball(args, cfg), cfg)


def cmd_probe(args: argparse.Namespace) -> int:
    from .video_io import probe

    info = probe(args.video)
    print(json.dumps(info.to_dict(), indent=2) if args.json else info.summary())
    return 0


def cmd_plot(args: argparse.Namespace) -> int:
    from .diagnostics import plot_track
    from .pipeline import output_dir_for

    _, video, _, res = _cached(args)
    out = Path(args.dest or output_dir_for(video, args.out)) / f"{video.stem}_track.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    plot_track(res, out)
    print(out)
    return 0


def cmd_review(args: argparse.Namespace) -> int:
    from .pipeline import output_dir_for
    from .review import review_sheet

    cfg, video, fd, res = _cached(args)
    out = Path(args.dest or output_dir_for(video, args.out)) / f"{video.stem}_touches.jpg"
    out.parent.mkdir(parents=True, exist_ok=True)
    review_sheet(fd, res, out, cfg)
    print(out)
    return 0


def cmd_still(args: argparse.Namespace) -> int:
    import cv2

    from .overlay import render_still

    cfg, video, fd, res = _cached(args)
    for f in args.frames:
        img = render_still(fd, res, f, cfg)
        out = Path(args.dest) / f"{video.stem}_f{f:04d}.jpg"
        out.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(out), img, [cv2.IMWRITE_JPEG_QUALITY, 90])
        print(out)
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="juggle-cv", description=__doc__)
    ap.add_argument("-v", "--verbose", action="store_true")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("analyze", help="analyse one video")
    p.add_argument("video")
    _common(p)
    p.set_defaults(func=cmd_analyze)

    p = sub.add_parser("batch", help="analyse every video in a folder")
    p.add_argument("folder")
    _common(p)
    p.set_defaults(func=cmd_batch)

    p = sub.add_parser("benchmark", help="per-stage timing on CPU and/or GPU")
    p.add_argument("video")
    p.add_argument("--frames", type=int, default=120)
    p.add_argument("--devices", default="cuda,cpu")
    p.add_argument("--json", default=None)
    _common(p)
    p.set_defaults(func=cmd_benchmark)

    p = sub.add_parser("probe", help="print container/codec/timing summary of a video")
    p.add_argument("video")
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=cmd_probe)

    for name, fn, hlp in (
        ("plot", cmd_plot, "diagnostic plot of the track and fitted arcs (needs matplotlib)"),
        ("review", cmd_review, "contact sheet of every detected touch, for checking labels"),
    ):
        p = sub.add_parser(name, help=hlp)
        p.add_argument("video")
        p.add_argument("--dest", default=None)
        _common(p)
        p.set_defaults(func=fn)

    p = sub.add_parser("still", help="render selected frames of an analysed video to JPEG")
    p.add_argument("video")
    p.add_argument("frames", type=int, nargs="+")
    p.add_argument("--dest", default="docs")
    _common(p)
    p.set_defaults(func=cmd_still)

    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO if args.verbose else logging.WARNING, format="%(levelname)s %(message)s")
    try:
        return int(args.func(args))
    except FileNotFoundError as exc:  # missing video or models: one clear line, no traceback
        print(f"juggle-cv: error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
