"""Video I/O: timestamps, geometry and formats, on small generated clips.

Clips are generated on the fly (PyAV, or the ffmpeg CLI for formats PyAV
cannot easily produce); no project videos are needed. Tests that need the
ffmpeg CLI or a specific encoder are skipped when it is unavailable.
"""

from __future__ import annotations

import shutil
import subprocess
from fractions import Fraction
from pathlib import Path

import av
import numpy as np
import pytest

from juggle_cv.video_io import VideoWriter, probe, read_frames

FFMPEG = shutil.which("ffmpeg")
needs_ffmpeg = pytest.mark.skipif(FFMPEG is None, reason="ffmpeg CLI not installed")


def _frame(i: int, w: int = 160, h: int = 96) -> np.ndarray:
    """Dark frame with a small bright square that moves every frame."""
    img = np.full((h, w, 3), 12, np.uint8)
    x = 10 + (i * 7) % (w - 30)
    img[40:52, x : x + 12] = (240, 240, 240)
    return img


def _write_pyav(path: Path, pts: list[int], tb: Fraction, frames: list[np.ndarray] | None = None) -> None:
    with av.open(str(path), "w") as c:
        s = c.add_stream("libx264", rate=30)
        s.width, s.height, s.pix_fmt = 160, 96, "yuv420p"
        s.time_base = tb
        s.codec_context.time_base = tb
        for i, p in enumerate(pts):
            img = frames[i] if frames is not None else _frame(i)
            f = av.VideoFrame.from_ndarray(img, format="bgr24")
            f.pts, f.time_base = p, tb
            for pkt in s.encode(f):
                c.mux(pkt)
        for pkt in s.encode():
            c.mux(pkt)


def _ffmpeg(*args: str) -> None:
    subprocess.run([FFMPEG, "-v", "error", "-y", *args], check=True)


def _has_display_rotation() -> bool:
    out = subprocess.run([FFMPEG, "-v", "quiet", "-h", "full"], capture_output=True, text=True).stdout
    return "-display_rotation" in out


def _testsrc(out: Path, *extra: str, size: str = "128x96", n: int = 12, rate: int = 25) -> Path:
    _ffmpeg("-f", "lavfi", "-i", f"testsrc2=size={size}:rate={rate}", "-frames:v", str(n), *extra, str(out))
    return out


# ---------------------------------------------------------------- timing
def test_vfr_and_non_zero_start(tmp_path: Path) -> None:
    tb = Fraction(1, 90000)
    rng = np.random.default_rng(0)
    gaps = rng.integers(1500, 6000, 40)  # 15-60 fps, irregular
    pts = (5 * 90000 + np.concatenate([[0], np.cumsum(gaps)])).tolist()
    path = tmp_path / "vfr.mp4"
    _write_pyav(path, pts, tb)
    info = probe(path)
    assert info.vfr
    assert info.num_frames == len(pts)
    frames = list(read_frames(path, info=info))
    assert len(frames) == len(pts)
    t = np.array([f.t for f in frames])
    expected = (np.array(pts) - pts[0]) / 90000.0
    np.testing.assert_allclose(t, expected, atol=1.0 / 90000)
    assert info.start_time_s == pytest.approx(5.0, abs=0.05)


def test_writer_reproduces_source_timestamps(tmp_path: Path) -> None:
    tb = Fraction(1, 90000)
    pts = (3 * 90000 + np.cumsum([0, 3003, 3003, 1500, 4500, 3003, 2002, 3003, 3003, 6006, 3003])).tolist()
    src = tmp_path / "src.mp4"
    _write_pyav(src, pts, tb)
    info = probe(src)
    out = tmp_path / "out.mp4"
    with VideoWriter(out, info.width, info.height, info.time_base, info.nominal_fps) as wr:
        src_frames = list(read_frames(src, info=info))
        for fr in src_frames:
            wr.write(fr.image, fr.pts)
    out_info = probe(out)
    out_frames = list(read_frames(out, info=out_info))
    assert len(out_frames) == len(src_frames)
    np.testing.assert_allclose([f.t for f in out_frames], [f.t for f in src_frames], atol=2e-5)
    assert out_info.vfr == info.vfr
    assert (out_info.width, out_info.height) == (info.width, info.height)


def test_duplicate_frames_flagged_but_small_motion_is_not(tmp_path: Path) -> None:
    order = [0, 1, 1, 2, 3, 3, 3, 4, 5, 6]  # frames 2, 5, 6 repeat their predecessor
    frames = [_frame(i) for i in order]
    pts = [i * 3000 for i in range(len(order))]
    path = tmp_path / "dups.mp4"
    _write_pyav(path, pts, Fraction(1, 90000), frames)
    dup = [f.duplicate for f in read_frames(path)]
    assert dup == [False, False, True, False, False, True, True, False, False, False]


# ---------------------------------------------------------------- geometry
@needs_ffmpeg
def test_rotation_metadata_is_applied(tmp_path: Path) -> None:
    raw = _testsrc(tmp_path / "raw.mp4", "-vf", "transpose=1", "-c:v", "libx264", "-pix_fmt", "yuv420p")
    rot = tmp_path / "rot.mp4"
    # Newer ffmpeg ignores the "rotate" tag and has -display_rotation instead.
    if _has_display_rotation():
        _ffmpeg("-display_rotation:v:0", "90", "-i", str(raw), "-c", "copy", str(rot))
    else:
        _ffmpeg("-i", str(raw), "-c", "copy", "-metadata:s:v:0", "rotate=90", str(rot))
    ref = _testsrc(tmp_path / "ref.mp4", "-c:v", "libx264", "-pix_fmt", "yuv420p")
    info = probe(rot)
    assert info.rotation == 90
    assert (info.width, info.height) == (128, 96)
    a = next(read_frames(rot)).image.astype(int)
    b = next(read_frames(ref)).image.astype(int)
    assert a.shape == b.shape
    assert np.abs(a - b).mean() < 6  # same picture up to codec noise


@needs_ffmpeg
def test_non_square_pixels_are_resampled(tmp_path: Path) -> None:
    p = _testsrc(tmp_path / "sar.mp4", "-vf", "setsar=2/1", "-c:v", "libx264", "-pix_fmt", "yuv420p")
    info = probe(p)
    assert info.sample_aspect_ratio == "2:1"
    assert (info.width, info.height) == (256, 96)
    assert next(read_frames(p)).image.shape == (96, 256, 3)


def test_odd_dimensions_are_padded_on_output(tmp_path: Path) -> None:
    src = tmp_path / "odd.mkv"
    with av.open(str(src), "w") as c:
        s = c.add_stream("ffv1", rate=25)
        s.width, s.height, s.pix_fmt = 101, 57, "yuv444p"
        for i in range(5):
            f = av.VideoFrame.from_ndarray(_frame(i, 101, 57), format="bgr24")
            f.pts = i
            for pkt in s.encode(f):
                c.mux(pkt)
        for pkt in s.encode():
            c.mux(pkt)
    info = probe(src)
    assert (info.width, info.height) == (101, 57)
    out = tmp_path / "odd_out.mp4"
    with VideoWriter(out, info.width, info.height, info.time_base, info.nominal_fps) as wr:
        for fr in read_frames(src, info=info):
            wr.write(fr.image, fr.pts)
    oi = probe(out)
    assert (oi.width, oi.height) == (102, 58)
    assert oi.num_frames == 5


# ---------------------------------------------------------------- formats
FORMATS = {
    "h264_yuv422_10bit": ("x.mkv", ["-c:v", "libx264", "-pix_fmt", "yuv422p10le"], "libx264"),
    "h264_yuv444": ("x.mp4", ["-c:v", "libx264", "-pix_fmt", "yuv444p"], "libx264"),
    "h264_full_range": ("x.mp4", ["-c:v", "libx264", "-pix_fmt", "yuvj420p"], "libx264"),
    "hevc_10bit": (
        "x.mp4",
        ["-c:v", "libx265", "-pix_fmt", "yuv420p10le", "-x265-params", "log-level=error"],
        "libx265",
    ),
    "vp9_webm": ("x.webm", ["-c:v", "libvpx-vp9", "-deadline", "realtime", "-cpu-used", "8"], "libvpx-vp9"),
    "av1_mkv": ("x.mkv", ["-c:v", "libaom-av1", "-cpu-used", "8", "-crf", "40", "-b:v", "0"], "libaom-av1"),
    "mpeg4_avi": ("x.avi", ["-c:v", "mpeg4"], "mpeg4"),
    "prores_mov": ("x.mov", ["-c:v", "prores_ks"], "prores_ks"),
}


def _has_encoder(name: str) -> bool:
    if FFMPEG is None:
        return False
    out = subprocess.run([FFMPEG, "-hide_banner", "-encoders"], capture_output=True, text=True).stdout
    return f" {name} " in out


@pytest.mark.parametrize("name", list(FORMATS))
def test_decodes_common_formats(tmp_path: Path, name: str) -> None:
    fname, args, enc = FORMATS[name]
    if not _has_encoder(enc):
        pytest.skip(f"encoder {enc} not available")
    p = _testsrc(tmp_path / fname, *args, n=8)
    info = probe(p)
    frames = list(read_frames(p, info=info))
    assert len(frames) == info.num_frames == 8
    assert frames[0].image.shape == (96, 128, 3) and frames[0].image.dtype == np.uint8
    assert not any(f.duplicate for f in frames)


@needs_ffmpeg
def test_interlaced_input_is_detected_and_deinterlaced(tmp_path: Path) -> None:
    p = _testsrc(
        tmp_path / "i.mp4", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-flags", "+ildct+ilme",
        "-x264opts", "tff=1", size="128x96", n=10,
    )  # fmt: skip
    info = probe(p)
    assert info.interlaced
    frames = list(read_frames(p, info=info))
    assert len(frames) == 10  # bwdif in send_frame mode keeps the frame count
    t = [f.t for f in frames]
    assert all(b > a for a, b in zip(t, t[1:]))


@needs_ffmpeg
def test_hdr_transfer_is_reported_not_fatal(tmp_path: Path) -> None:
    if not _has_encoder("libx265"):
        pytest.skip("libx265 not available")
    p = _testsrc(
        tmp_path / "hdr.mp4", "-c:v", "libx265", "-pix_fmt", "yuv420p10le", "-color_trc", "smpte2084",
        "-color_primaries", "bt2020", "-colorspace", "bt2020nc",
        # Newer ffmpeg takes the colour tags from the frames, not the options above.
        "-vf", "format=yuv420p10le,setparams=color_trc=smpte2084:color_primaries=bt2020:colorspace=bt2020nc",
        "-x265-params", "log-level=error", n=4,
    )  # fmt: skip
    info = probe(p)
    assert info.hdr_transfer is not None
    assert any("HDR" in w for w in info.warnings)
    assert len(list(read_frames(p, info=info))) == 4


# ---------------------------------------------------------------- audio
@needs_ffmpeg
@pytest.mark.parametrize("acodec,ext", [("aac", "mp4"), ("pcm_s16le", "mov")])
def test_audio_is_carried_through(tmp_path: Path, acodec: str, ext: str) -> None:
    src = tmp_path / f"av.{ext}"
    _ffmpeg(
        "-f", "lavfi", "-i", "testsrc2=size=128x96:rate=25",
        "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=48000",
        "-t", "2", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", acodec, str(src),
    )  # fmt: skip
    info = probe(src)
    assert info.has_audio
    out = tmp_path / "out.mp4"
    with VideoWriter(out, info.width, info.height, info.time_base, info.nominal_fps, audio_from=str(src)) as wr:
        for fr in read_frames(src, info=info):
            wr.write(fr.image, fr.pts)
    with av.open(str(out)) as c:
        assert c.streams.audio, "audio stream missing"
        a = c.streams.audio[0]
        dur = sum(float(p.duration * p.time_base) for p in c.demux(a) if p.duration)
    assert dur == pytest.approx(2.0, abs=0.1)
