"""Video probing, decoding and encoding that carry presentation timestamps.

Time is never derived as ``frame_index / fps``. Every decoded frame carries its
own presentation timestamp (PTS), and the writer re-uses the source PTS values,
so variable-frame-rate input stays variable and a non-zero start time is kept.

Decoding normalises geometry so the rest of the pipeline sees what a player
would show: display-matrix rotation is applied, non-square pixels are
resampled to square pixels, and interlaced streams are deinterlaced (bwdif).
Pixel formats (8/10-bit, 4:2:0/4:2:2/4:4:4, full/limited range) are converted
to BGR by libswscale. HDR transfer functions (PQ/HLG) are detected and
reported but not tone-mapped.

Everything is streamed: memory use does not grow with clip length.
"""

from __future__ import annotations

import logging
from collections.abc import Iterator
from dataclasses import asdict, dataclass, field
from fractions import Fraction
from pathlib import Path

import av
import av.filter
import cv2
import numpy as np

log = logging.getLogger(__name__)

HDR_TRANSFERS = {16: "smpte2084 (PQ)", 18: "arib-std-b67 (HLG)"}  # AVColorTransferCharacteristic
MP4_AUDIO_COPY = {"aac", "mp3", "alac", "ac3", "eac3", "opus", "flac"}
# Duplicate-frame detection: frames are compared as greyscale images with the
# longer side reduced to DUP_SIDE pixels. Two frames count as identical when
# the 99.9th percentile of the absolute difference is below DUP_THRESHOLD grey
# levels (codec noise on a repeated frame), so a small moving object in an
# otherwise static, dark scene still counts as a change. DUP_SIDE only sets the
# comparison resolution (relative to the frame, any input size); it trades
# speed against sensitivity to very small moving objects, and the ball is many
# pixels wide at this size in every clip tested.
DUP_SIDE = 480
DUP_PERCENTILE = 99.9
DUP_THRESHOLD = 8.0


@dataclass
class VideoInfo:
    path: str
    container: str
    codec: str
    pix_fmt: str
    coded_width: int
    coded_height: int
    width: int  # display width after rotation and SAR correction
    height: int
    rotation: int  # degrees counter-clockwise applied to decoded frames
    sample_aspect_ratio: str
    interlaced: bool
    color_range: str
    hdr_transfer: str | None
    has_audio: bool
    audio_codec: str | None
    time_base: Fraction
    start_time_s: float  # PTS of the first video frame, seconds
    num_frames: int  # from demuxing every packet (exact)
    duration_s: float  # last PTS - first PTS + last frame duration
    nominal_fps: float  # container average rate (informational only)
    fps_from_pts_median: float
    dt_min_s: float
    dt_max_s: float
    dt_std_s: float
    vfr: bool
    duplicate_pts: int
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        d = asdict(self)
        d["time_base"] = f"{self.time_base.numerator}/{self.time_base.denominator}"
        return d

    def summary(self) -> str:
        rot = f", rotation {self.rotation} deg" if self.rotation else ""
        sar = f", SAR {self.sample_aspect_ratio}" if self.sample_aspect_ratio not in ("1:1", "0:1") else ""
        mode = "VFR" if self.vfr else "CFR"
        lines = [
            f"{Path(self.path).name}",
            f"  {self.container} / {self.codec} {self.pix_fmt}, {self.coded_width}x{self.coded_height} coded"
            f" -> {self.width}x{self.height} display{rot}{sar}{', interlaced' if self.interlaced else ''}",
            f"  {self.num_frames} frames, {self.duration_s:.3f} s, start PTS {self.start_time_s:.3f} s, "
            f"{mode}: median {self.fps_from_pts_median:.3f} fps from PTS "
            f"(dt {1000 * self.dt_min_s:.2f}-{1000 * self.dt_max_s:.2f} ms), nominal {self.nominal_fps:.3f}",
            f"  audio: {self.audio_codec or 'none'}{', HDR ' + self.hdr_transfer if self.hdr_transfer else ''}",
        ]
        lines += [f"  WARNING: {w}" for w in self.warnings]
        return "\n".join(lines)


@dataclass
class Frame:
    index: int
    pts: int  # in stream time_base units
    t: float  # seconds since the first frame
    image: np.ndarray  # BGR uint8, display orientation, square pixels
    duplicate: bool = False  # identical to the previous frame (conformed footage)


def _rotation_of(stream: av.video.stream.VideoStream, container: av.container.InputContainer) -> tuple[int, bool]:
    """Display rotation (degrees CCW) and interlacing, from the first decoded frame."""
    try:
        for frame in container.decode(stream):
            rot = int(round(getattr(frame, "rotation", 0) or 0)) % 360
            return rot, bool(getattr(frame, "interlaced_frame", False))
    except av.error.FFmpegError:
        pass
    return 0, False


def probe(path: str | Path) -> VideoInfo:
    path = str(path)
    warnings: list[str] = []
    with av.open(path) as c:
        vs = c.streams.video[0]
        cc = vs.codec_context
        tb = vs.time_base
        audio = c.streams.audio[0] if c.streams.audio else None
        pts = []
        for pkt in c.demux(vs):
            if pkt.pts is not None and pkt.size > 0:
                pts.append(pkt.pts)
        sar = cc.sample_aspect_ratio or Fraction(1, 1)
        rate = vs.average_rate or vs.guessed_rate
        info_codec = cc.name
        pix_fmt = cc.pix_fmt or "unknown"
        cw, ch = cc.width, cc.height
        trc = getattr(cc, "color_trc", None)
        crange = {1: "limited", 2: "full"}.get(int(cc.color_range or 0), "unspecified")
        cont = c.format.name
        audio_codec = audio.codec_context.name if audio is not None else None
    with av.open(path) as c2:
        rotation, interlaced = _rotation_of(c2.streams.video[0], c2)
    pts_arr = np.unique(np.asarray(pts, np.int64))
    dup_pts = len(pts) - len(pts_arr)
    if dup_pts:
        warnings.append(f"{dup_pts} packets share a PTS with another packet")
    if len(pts_arr) >= 2:
        dts = np.diff(pts_arr) * float(tb)
        med = float(np.median(dts))
        dmin, dmax, dstd = float(dts.min()), float(dts.max()), float(dts.std())
        # One timebase tick of jitter is rounding, not VFR.
        tick = float(tb)
        vfr = (dmax - dmin) > max(2 * tick, 0.02 * med)
        duration = float((pts_arr[-1] - pts_arr[0]) * tb) + med
    else:
        med = dmin = dmax = dstd = 0.0
        vfr = False
        duration = 0.0
        warnings.append("fewer than two video frames")
    start = float(pts_arr[0] * tb) if len(pts_arr) else 0.0
    w, h = cw, ch
    if sar and sar != 1 and sar.numerator > 0:
        w = int(round(cw * float(sar)))
    if rotation in (90, 270):
        w, h = h, w
    if rotation not in (0, 90, 180, 270):
        warnings.append(f"display rotation {rotation} deg is not a multiple of 90; ignored")
        rotation = 0
    hdr = HDR_TRANSFERS.get(int(trc)) if trc is not None else None
    if hdr:
        warnings.append(f"HDR transfer {hdr}: frames are converted to 8-bit without tone mapping (untested)")
    if med > 0 and 1 / med < 12:
        warnings.append(f"low frame rate ({1 / med:.1f} fps): short flights may have too few samples")
    return VideoInfo(
        path=path, container=cont, codec=info_codec, pix_fmt=pix_fmt, coded_width=cw, coded_height=ch,
        width=w, height=h, rotation=rotation, sample_aspect_ratio=f"{sar.numerator}:{sar.denominator}",
        interlaced=interlaced, color_range=crange, hdr_transfer=hdr, has_audio=audio_codec is not None,
        audio_codec=audio_codec, time_base=tb, start_time_s=start, num_frames=len(pts_arr),
        duration_s=duration, nominal_fps=float(rate) if rate else 0.0,
        fps_from_pts_median=1 / med if med > 0 else 0.0, dt_min_s=dmin, dt_max_s=dmax, dt_std_s=dstd,
        vfr=bool(vfr), duplicate_pts=dup_pts, warnings=warnings,
    )  # fmt: skip


class _Deinterlacer:
    def __init__(self, stream: av.video.stream.VideoStream) -> None:
        self.graph = av.filter.Graph()
        src = self.graph.add_buffer(template=stream)
        flt = self.graph.add("bwdif", "mode=send_frame:parity=auto:deint=interlaced")
        sink = self.graph.add("buffersink")
        src.link_to(flt)
        flt.link_to(sink)
        self.graph.configure()

    def __call__(self, frame: av.VideoFrame | None) -> list[av.VideoFrame]:
        self.graph.push(frame)
        out = []
        while True:
            try:
                out.append(self.graph.pull())
            except (av.error.BlockingIOError, av.error.EOFError):
                break
        return out


def _to_display(frame: av.VideoFrame, rotation: int, sar: Fraction) -> np.ndarray:
    img = frame.to_ndarray(format="bgr24")
    if sar and sar != 1 and sar.numerator > 0:
        img = cv2.resize(img, (int(round(img.shape[1] * float(sar))), img.shape[0]), interpolation=cv2.INTER_LINEAR)
    if rotation:
        img = np.ascontiguousarray(np.rot90(img, k=rotation // 90))
    return img


def _thumb(img: np.ndarray) -> np.ndarray:
    h, w = img.shape[:2]
    s = DUP_SIDE / max(h, w)
    small = cv2.resize(img, (max(1, int(w * s)), max(1, int(h * s))), interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(small, cv2.COLOR_BGR2GRAY).astype(np.int16)


def frames_identical(a: np.ndarray, b: np.ndarray) -> bool:
    diff = np.abs(a - b).ravel()
    k = int(len(diff) * DUP_PERCENTILE / 100.0)
    k = min(max(k, 0), len(diff) - 1)
    return float(np.partition(diff, k)[k]) < DUP_THRESHOLD


def read_frames(path: str | Path, max_frames: int | None = None, info: VideoInfo | None = None) -> Iterator[Frame]:
    """Yield display-oriented frames in presentation order with PTS times.

    ``t`` is relative to the first frame's PTS. Frames without a PTS (broken
    muxing) get the best-effort timestamp from the decoder or are extrapolated.
    """
    info = info or probe(path)
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        stream.thread_type = "AUTO"
        tb = stream.time_base
        sar = stream.codec_context.sample_aspect_ratio or Fraction(1, 1)
        deint = _Deinterlacer(stream) if info.interlaced else None
        t0_pts: int | None = None
        last_pts: int | None = None
        last_dur = 1
        prev_thumb: np.ndarray | None = None
        idx = 0

        def decoded() -> Iterator[av.VideoFrame]:
            for f in container.decode(stream):
                if deint is None:
                    yield f
                else:
                    yield from deint(f)
            if deint is not None:
                yield from deint(None)

        for vf in decoded():
            if max_frames is not None and idx >= max_frames:
                break
            pts = vf.pts if vf.pts is not None else getattr(vf, "best_effort_timestamp", None)
            if pts is None:
                pts = (last_pts if last_pts is not None else 0) + last_dur
            if last_pts is not None and pts <= last_pts:
                log.debug("non-increasing PTS %s after %s; skipping frame", pts, last_pts)
                continue
            if t0_pts is None:
                t0_pts = pts
            if last_pts is not None:
                last_dur = pts - last_pts
            last_pts = pts
            img = _to_display(vf, info.rotation, sar)
            th = _thumb(img)
            dup = prev_thumb is not None and prev_thumb.shape == th.shape and frames_identical(th, prev_thumb)
            prev_thumb = th
            yield Frame(index=idx, pts=int(pts), t=float((pts - t0_pts) * tb), image=img, duplicate=dup)
            idx += 1


class _AudioPassthrough:
    """Copies (or transcodes to AAC) the source audio, interleaved by time."""

    def __init__(self, src_path: str, out: av.container.OutputContainer) -> None:
        self.src = av.open(src_path)
        self.ist = self.src.streams.audio[0]
        self.copy = self.ist.codec_context.name in MP4_AUDIO_COPY
        if self.copy:
            self.ost = out.add_stream_from_template(self.ist)
        else:
            self.ost = out.add_stream("aac", rate=self.ist.codec_context.sample_rate or 48000)
            self.fifo = av.AudioFifo()
            self.resampler = av.AudioResampler(format="fltp", layout="stereo", rate=self.ost.codec_context.sample_rate)
        self.out = out
        self._packets = self.src.demux(self.ist)
        self._pending: av.Packet | None = None
        self.done = False

    def _mux_packet(self, pkt: av.Packet) -> None:
        if self.copy:
            pkt.stream = self.ost
            self.out.mux(pkt)
            return
        for fr in pkt.decode():
            for rf in self.resampler.resample(fr):
                self.fifo.write(rf)
            fs = self.ost.codec_context.frame_size or 1024
            while self.fifo.samples >= fs:
                for p in self.ost.encode(self.fifo.read(fs)):
                    self.out.mux(p)

    def feed_until(self, t_s: float | None) -> None:
        """Mux audio packets whose start time is <= t_s (None: everything)."""
        while not self.done:
            pkt = self._pending
            self._pending = None
            if pkt is None:
                try:
                    pkt = next(self._packets)
                except StopIteration:
                    self.done = True
                    break
                if pkt.size == 0 or pkt.dts is None:
                    continue
            ts = float(pkt.pts * pkt.time_base) if pkt.pts is not None else None
            if t_s is not None and ts is not None and ts > t_s:
                self._pending = pkt
                break
            self._mux_packet(pkt)

    def close(self) -> None:
        self.feed_until(None)
        if not self.copy:
            for p in self.ost.encode(None):
                self.out.mux(p)
        self.src.close()


class VideoWriter:
    """H.264 / yuv420p MP4 writer that reproduces the source timestamps.

    yuv420p needs even dimensions; odd sizes are padded by one pixel on the
    right/bottom (edge replication) rather than cropped.
    """

    def __init__(
        self,
        path: str | Path,
        width: int,
        height: int,
        time_base: Fraction,
        nominal_fps: float,
        crf: int = 18,
        preset: str = "medium",
        audio_from: str | None = None,
    ) -> None:
        self._container = av.open(str(path), mode="w", options={"movflags": "+faststart"})
        rate = Fraction(nominal_fps).limit_denominator(1001) if nominal_fps > 0 else Fraction(30)
        self._stream = self._container.add_stream("libx264", rate=rate)
        self._stream.width = width + width % 2
        self._stream.height = height + height % 2
        self._stream.pix_fmt = "yuv420p"
        self._stream.time_base = time_base
        self._stream.codec_context.time_base = time_base
        self._stream.options = {"crf": str(crf), "preset": preset}
        self._tb = time_base
        self._last_pts: int | None = None
        self._audio = _AudioPassthrough(audio_from, self._container) if audio_from else None

    def write(self, image_bgr: np.ndarray, pts: int) -> None:
        if self._last_pts is not None and pts <= self._last_pts:
            pts = self._last_pts + 1  # keep strictly increasing
        self._last_pts = pts
        h, w = image_bgr.shape[:2]
        if (w, h) != (self._stream.width, self._stream.height):
            image_bgr = cv2.copyMakeBorder(
                image_bgr, 0, self._stream.height - h, 0, self._stream.width - w, cv2.BORDER_REPLICATE
            )
        frame = av.VideoFrame.from_ndarray(np.ascontiguousarray(image_bgr), format="bgr24")
        frame.pts = pts
        frame.time_base = self._tb
        for packet in self._stream.encode(frame):
            self._container.mux(packet)
        if self._audio is not None:
            self._audio.feed_until(float(pts * self._tb))

    def close(self) -> None:
        for packet in self._stream.encode():
            self._container.mux(packet)
        if self._audio is not None:
            self._audio.close()
        self._container.close()

    def __enter__(self) -> VideoWriter:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()
