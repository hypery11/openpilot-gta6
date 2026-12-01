"""Recorded-video playback source: `VideoFileSource`.

- Video files (mp4 / mov / avi…, OpenCV FFMPEG backend), image folders (natural filename order), or a single image.
- Real-time mode (default): a background thread releases frames on schedule according to the video timeline (PTS), behaving like the camera:
  when the consumer can't keep up it only gets the newest frame (the ones in between are dropped).
- Fast mode (`fast=True`, --fast on the CLI): each read() decodes the next frame directly, with no waiting and no dropped frames.
- `loop=True`: start over after the end; the timeline continues (timestamps stay monotonically increasing).
- Timestamps:
  - Default (real-time mode): `time.monotonic_ns()` at the moment the frame is released, same as the camera.
  - Synthetic (`synthetic_ts=True`; on by default in fast mode): monotonic time at start() + the video timeline,
    so even when processing runs faster or slower than real time, downstream (optical-flow speed, TTC) sees the video's original time intervals.
"""

from __future__ import annotations

import logging
import re
import threading
import time
from pathlib import Path
from typing import Any
from collections.abc import Iterator

import cv2
import numpy as np

from ..protocol import FMT_BGR24
from ..types import Frame
from .camera import LatestFrameSlot

__all__ = ["IMAGE_EXTENSIONS", "VideoFileSource", "list_image_files"]

log = logging.getLogger(__name__)

IMAGE_EXTENSIONS = frozenset({".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp", ".ppm", ".pgm"})


def _natural_key(p: Path) -> list[Any]:
    return [int(t) if t.isdigit() else t.casefold() for t in re.split(r"(\d+)", p.name)]


def list_image_files(directory: str | Path) -> list[Path]:
    """Images in a folder, in natural filename order (frame2 before frame10)."""
    d = Path(directory)
    files = [p for p in d.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS]
    return sorted(files, key=_natural_key)


class _CaptureReader:
    """cv2.VideoCapture wrapper: next() -> (bgr, pts seconds, index within the file)."""

    def __init__(self, path: Path, fps_override: float | None, start_frame: int) -> None:
        self.path = path
        self.fps_override = fps_override
        self.start_frame = max(0, int(start_frame))
        self.cap: Any = None
        self._open()
        fps = float(self.cap.get(cv2.CAP_PROP_FPS) or 0.0)
        self.fps = float(fps_override) if fps_override else (fps if 1.0 <= fps <= 1000.0 else 30.0)
        n = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        self.frame_count: int | None = n if n > 0 else None

    def _open(self) -> None:
        if self.cap is not None:
            self.cap.release()
        self.cap = cv2.VideoCapture(str(self.path))
        if not self.cap.isOpened():
            raise ValueError(f"Cannot open video: {self.path}")
        if self.start_frame:
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, self.start_frame)
        self.index = self.start_frame - 1
        self._last_pts: float | None = None

    def next(self) -> tuple[np.ndarray, float, int] | None:
        ok, img = self.cap.read()
        if not ok or img is None:
            return None
        self.index += 1
        pts: float | None = None
        if not self.fps_override:
            ms = float(self.cap.get(cv2.CAP_PROP_POS_MSEC))
            if np.isfinite(ms) and ms >= 0:
                pts = ms / 1000.0
        if pts is None or (self._last_pts is not None and pts <= self._last_pts):
            # no reliable PTS (or it went backwards): step at a fixed frame rate
            pts = self.index / self.fps if self._last_pts is None else self._last_pts + 1.0 / self.fps
        self._last_pts = pts
        return img, pts, self.index

    def rewind(self) -> None:
        self._open()  # reopening the file is more reliable than seek (seek is inaccurate for some codecs)

    def close(self) -> None:
        if self.cap is not None:
            self.cap.release()
            self.cap = None


class _ImageReader:
    """Image list: next() -> (bgr, index / fps, index). Unreadable images are skipped."""

    def __init__(self, files: list[Path], fps: float | None, start_frame: int) -> None:
        if not files:
            raise ValueError("No images in the folder")
        self.files = files
        self.fps = float(fps) if fps else 30.0
        self.frame_count: int | None = len(files)
        self.start_frame = max(0, int(start_frame))
        self.i = self.start_frame

    def next(self) -> tuple[np.ndarray, float, int] | None:
        while self.i < len(self.files):
            idx = self.i
            self.i += 1
            img = cv2.imread(str(self.files[idx]), cv2.IMREAD_COLOR)
            if img is None:
                log.warning("Cannot read image, skipping: %s", self.files[idx])
                continue
            return img, idx / self.fps, idx
        return None

    def rewind(self) -> None:
        self.i = self.start_frame

    def close(self) -> None:
        pass


class VideoFileSource:
    """Plays back a recording (implements `FrameSource`).

    Parameters:
        path: video file, image folder or single image.
        fast: output as fast as possible (no waiting, no dropped frames); real time by default.
        loop: start over after the end.
        synthetic_ts: synthesize monotonic timestamps from the video timeline; None = only in fast mode.
        speed: playback speed multiplier in real-time mode (timestamps still follow the video timeline).
        fps: override the frame rate (image folders default to 30).
        start_frame: frame to start from.
        max_frames: maximum number of frames to output (including loops).
    """

    def __init__(
        self,
        path: str | Path,
        *,
        fast: bool = False,
        loop: bool = False,
        synthetic_ts: bool | None = None,
        speed: float = 1.0,
        fps: float | None = None,
        start_frame: int = 0,
        max_frames: int | None = None,
        name: str = "video",
    ) -> None:
        self.path = Path(path)
        self.fast = bool(fast)
        self.loop = bool(loop)
        self.synthetic_ts = self.fast if synthetic_ts is None else bool(synthetic_ts)
        if speed <= 0:
            raise ValueError("speed must be > 0")
        self.speed = float(speed)
        self.fps_override = fps
        self.start_frame = int(start_frame)
        self.max_frames = max_frames
        self.name = name
        self._reader: _CaptureReader | _ImageReader | None = None
        self._thread: threading.Thread | None = None
        self._stop = threading.Event()
        self._slot = LatestFrameSlot()
        self._finished = False
        self._stopped = False
        self._t0_ns = 0
        self._seq = 0
        self._last_seq = 0
        self._delivered = 0
        self._media_offset = 0.0
        self._first_pts: float | None = None
        self._last_media_t = 0.0
        self._source_tag = "video"

    # ---- properties ----

    @property
    def fps(self) -> float:
        return self._reader.fps if self._reader is not None else float(self.fps_override or 0.0)

    @property
    def frame_count(self) -> int | None:
        return self._reader.frame_count if self._reader is not None else None

    @property
    def finished(self) -> bool:
        """No more frames (finished without looping, or max_frames reached)."""
        return self._finished

    # ---- FrameSource ----

    def start(self) -> None:
        if self._reader is not None:
            return
        self._reader = self._make_reader()
        self._finished = False
        self._stopped = False
        self._seq = self._last_seq = self._delivered = 0
        self._media_offset = 0.0
        self._first_pts = None
        self._last_media_t = 0.0
        self._t0_ns = time.monotonic_ns()
        if not self.fast:
            self._stop = threading.Event()
            self._slot = LatestFrameSlot()
            self._thread = threading.Thread(target=self._run, name="opgta6-video", daemon=True)
            self._thread.start()

    def read(self, timeout_s: float = 0.1) -> Frame | None:
        """Real-time mode: newest frame newer than the last one (None on timeout). Fast mode: next frame (None at the end). Returns None after stop()."""
        if self._reader is None:
            if self._stopped:
                return None
            raise RuntimeError("VideoFileSource has not been start()ed")
        if self.fast:
            item = self._next_item()
            if item is None:
                self._finished = True
                return None
            return self._make_frame(*item, wall_ns=time.monotonic_ns())
        frame = self._slot.wait_newer(self._last_seq, timeout_s)
        if frame is not None:
            self._last_seq = frame.seq
        return frame

    def stop(self) -> None:
        self._stopped = True
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None
        self._slot.close()
        if self._reader is not None:
            self._reader.close()
            self._reader = None

    def __enter__(self) -> VideoFileSource:
        self.start()
        return self

    def __exit__(self, *exc: object) -> None:
        self.stop()

    def __iter__(self) -> Iterator[Frame]:
        """Read frame by frame until the end (starts automatically if not started)."""
        if self._reader is None:
            self.start()
        while True:
            f = self.read(0.5)
            if f is not None:
                yield f
            elif self._finished or self._stopped:
                return

    # ---- internals ----

    def _make_reader(self) -> _CaptureReader | _ImageReader:
        p = self.path
        if p.is_dir():
            self._source_tag = "images"
            return _ImageReader(list_image_files(p), self.fps_override, self.start_frame)
        if not p.exists():
            raise FileNotFoundError(f"Video or folder not found: {p}")
        if p.suffix.lower() in IMAGE_EXTENSIONS:
            self._source_tag = "images"
            return _ImageReader([p], self.fps_override, self.start_frame)
        self._source_tag = "video"
        return _CaptureReader(p, self.fps_override, self.start_frame)

    def _next_item(self) -> tuple[np.ndarray, float, int] | None:
        """Next (image, video timeline seconds, index within the file); handles looping and max_frames."""
        reader = self._reader
        if reader is None:
            return None
        if self.max_frames is not None and self._delivered >= self.max_frames:
            return None
        item = reader.next()
        if item is None:
            if not self.loop or self._delivered == 0:
                return None
            # looping: the next round's timeline starts one frame after the last frame of the previous round
            self._media_offset = self._last_media_t + 1.0 / reader.fps
            self._first_pts = None
            reader.rewind()
            item = reader.next()
            if item is None:
                return None
        img, pts, idx = item
        if self._first_pts is None:
            self._first_pts = pts
        media_t = self._media_offset + (pts - self._first_pts)
        self._last_media_t = media_t
        return img, media_t, idx

    def _make_frame(self, img: np.ndarray, media_t: float, idx: int, wall_ns: int) -> Frame:
        if img.ndim == 2:
            img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        elif img.shape[2] == 4:
            img = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
        img = np.ascontiguousarray(img)
        self._seq += 1
        self._delivered += 1
        t = self._t0_ns + int(round(media_t * 1e9)) if self.synthetic_ts else wall_ns
        h, w = img.shape[:2]
        return Frame(seq=self._seq, t_capture_ns=t, width=w, height=h, fmt=FMT_BGR24, data=img,
                     source=self._source_tag, frame_index=idx)

    def _run(self) -> None:
        error: BaseException | None = None
        try:
            while not self._stop.is_set():
                item = self._next_item()
                if item is None:
                    break
                img, media_t, idx = item
                due_ns = self._t0_ns + int(media_t / self.speed * 1e9)
                delay = (due_ns - time.monotonic_ns()) / 1e9
                if delay > 0 and self._stop.wait(delay):
                    break
                self._slot.publish(self._make_frame(img, media_t, idx, wall_ns=time.monotonic_ns()))
        except BaseException as e:  # noqa: BLE001 — raised from read()
            error = e
        finally:
            if not self._stop.is_set():
                self._finished = True
            self._slot.close(error)
