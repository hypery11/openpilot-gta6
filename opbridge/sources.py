"""Frame sources: rpbridge / simulator shared memory (live), opbridge recordings (replay), and small image helpers."""

from __future__ import annotations

import json
import time
from pathlib import Path
import cv2
import numpy as np


def bgr_to_nv12(bgr: np.ndarray) -> np.ndarray:
    h, w = bgr.shape[:2]
    i420 = cv2.cvtColor(bgr, cv2.COLOR_BGR2YUV_I420)
    nv12 = np.empty((h * 3 // 2, w), np.uint8)
    nv12[:h] = i420[:h]
    u = i420[h: h + h // 4].reshape(h // 2, w // 2)
    v = i420[h + h // 4:].reshape(h // 2, w // 2)
    nv12[h:, 0::2] = u
    nv12[h:, 1::2] = v
    return nv12


class LiveFrames:
    """rpbridge shared memory: take the newest frame whose content has
    changed (game 30 fps, stream 60 fps → duplicate content skipped)."""

    def __init__(self, shm: str | None = None) -> None:
        from opgta6.ipc.shm import FrameRingReader

        self.r = FrameRingReader(shm) if shm else FrameRingReader()
        if not self.r.open(wait_s=5.0):
            raise SystemExit(f"[opbridge] shared memory {shm or '/rpb_frames'} not found: start scripts/run_bridge.sh (or opgta6.sim) first")
        self.last_key: int | None = None
        self.latest = None  # last frame read (may be duplicate content)
        self.picture_t = 0.0  # when the content handed out last first appeared (a duplicate keeps its first time)
        self.done = False
        self._capture_ns: int | None = None
        self._arrived = time.monotonic()

    def age_s(self, now: float) -> float:
        """Seconds since the stream delivered a frame. A still picture keeps arriving at 60 fps, so a growing age means that
        the stream has stalled and get() is handing out an old picture."""
        return max(0.0, now - self._arrived)

    def get(self, timeout_s: float) -> tuple[np.ndarray, float, dict | None] | None:
        """Prefer a frame with new content; if none arrives by the deadline (car stopped, image fully still) return the
        latest duplicate (timestamped with capture time). Otherwise
        a still image would leave openpilot with no frames."""
        deadline = time.monotonic() + timeout_s
        while True:
            f = self.r.read_latest()
            if f is not None:
                self.latest = f
                if f.t_capture_ns != self._capture_ns:
                    self._capture_ns, self._arrived = f.t_capture_ns, time.monotonic()
                key = f.t_source_ns or f.t_capture_ns
                if key != self.last_key:
                    self.last_key = key
                    self.picture_t = key / 1e9
                    return f.data, key / 1e9, None
            if time.monotonic() >= deadline:
                if self.latest is None or not self.r.writer_alive(1.0):
                    return None
                return self.latest.data, self.latest.t_capture_ns / 1e9, None
            time.sleep(0.002)


class ReplayFrames:
    """Recording replay at 20 Hz.

    opbridge's own recordings (--record: frames.mp4 + frames.jsonl with the speed / yaw rate at the time) → use the
    logged motion directly, so the same footage can be re-run for A/B (mask, focal length,
    pitch); old logs/drive_* (frames.mkv) → recompute optical flow from playback time.
    """

    def __init__(self, log_dir: Path, start_s: float = 0.0) -> None:
        p = next((log_dir / n for n in ("frames.mp4", "frames.mkv") if (log_dir / n).exists()), log_dir / "frames.mkv")
        self.cap = cv2.VideoCapture(str(p))
        if not self.cap.isOpened():
            raise SystemExit(f"[opbridge] cannot open {p}")
        self.meta: list[dict] = []
        mj = log_dir / "frames.jsonl"
        if p.suffix == ".mp4" and mj.exists():
            self.meta = [json.loads(line) for line in open(mj)]
        self.i = 0
        if start_s > 0:
            skip = int(round(start_s * 20))
            for _ in range(skip):
                if not self.cap.grab():
                    break
                self.i += 1
        self.done = False

    def get(self, timeout_s: float) -> tuple[np.ndarray, float, dict | None] | None:
        ok, bgr = self.cap.read()
        if not ok:
            self.done = True
            return None
        meta = self.meta[self.i] if self.i < len(self.meta) else None
        self.i += 1
        if bgr.shape[:2] != (1080, 1920):
            bgr = cv2.resize(bgr, (1920, 1080), interpolation=cv2.INTER_AREA)
        return bgr_to_nv12(bgr), self.i * 0.05, meta


def letterbox(y: np.ndarray) -> bool:
    """Cutscene (cinematic letterbox): top and bottom 4% nearly black (NV12
    black = 16) with picture in between. Same threshold as perception.py."""
    h = y.shape[0]
    b = max(1, int(h * 0.04))
    top, bot, mid = y[:b:2, ::8], y[h - b::2, ::8], y[h // 3: 2 * h // 3: 8, ::8]
    return bool(top.mean() < 22 and top.std() < 3 and bot.mean() < 22 and bot.std() < 3 and mid.mean() > 30)

