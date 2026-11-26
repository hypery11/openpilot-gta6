"""Data types shared across modules: frames and frame sources."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol

import numpy as np

from .protocol import FMT_BGR24, FMT_NV12


@dataclass
class Frame:
    """One frame. For NV12, data has shape (h*3//2, w); for BGR24, (h, w, 3)."""

    seq: int
    t_capture_ns: int
    width: int
    height: int
    fmt: int
    data: np.ndarray
    source: str = ""
    frame_index: int = 0
    t_source_ns: int = 0  # source time (simulator: game render time; 0 if unknown)
    _bgr: np.ndarray | None = field(default=None, repr=False)

    def bgr(self) -> np.ndarray:
        """BGR image (cached)."""
        if self._bgr is None:
            if self.fmt == FMT_BGR24:
                self._bgr = self.data
            elif self.fmt == FMT_NV12:
                import cv2

                self._bgr = cv2.cvtColor(self.data, cv2.COLOR_YUV2BGR_NV12)
            else:
                raise ValueError(f"unknown frame format {self.fmt}")
        return self._bgr

    def gray(self) -> np.ndarray:
        """Grayscale image (for NV12 this is the Y plane itself, not a copy)."""
        if self.fmt == FMT_NV12:
            return self.data[: self.height]
        import cv2

        return cv2.cvtColor(self.bgr(), cv2.COLOR_BGR2GRAY)

    def nv12(self) -> np.ndarray:
        """NV12 image (BGR frames are converted)."""
        if self.fmt == FMT_NV12:
            return self.data
        return bgr_to_nv12(self.bgr())


def bgr_to_nv12(bgr: np.ndarray) -> np.ndarray:
    """BGR -> NV12 (width and height must be even)."""
    import cv2

    h, w = bgr.shape[:2]
    i420 = cv2.cvtColor(bgr, cv2.COLOR_BGR2YUV_I420)
    y = i420[:h]
    u = i420[h : h + h // 4].reshape(h // 2, w // 2)
    v = i420[h + h // 4 :].reshape(h // 2, w // 2)
    uv = np.empty((h // 2, w), dtype=np.uint8)
    uv[:, 0::2] = u
    uv[:, 1::2] = v
    return np.vstack([y, uv])


class FrameSource(Protocol):
    """Frame source interface: Remote Play (shared memory), camera, video file, simulator."""

    name: str

    def start(self) -> None: ...

    def read(self, timeout_s: float = 0.1) -> Frame | None:
        """Return a frame newer than the last one returned, or None on timeout."""
        ...

    def stop(self) -> None: ...
