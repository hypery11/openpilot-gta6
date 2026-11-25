"""畫面來源：rpbridge／模擬器的共享記憶體（即時）、opbridge 錄影（重播），以及影像小工具。"""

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
    """rpbridge 共享記憶體：取最新、而且內容有更新的那張（遊戲 30 fps、串流 60 fps → 重複內容跳過）。"""

    def __init__(self, shm: str | None = None) -> None:
        from opgta6.ipc.shm import FrameRingReader

        self.r = FrameRingReader(shm) if shm else FrameRingReader()
        if not self.r.open(wait_s=5.0):
            raise SystemExit(f"[opbridge] shared memory {shm or '/rpb_frames'} not found: start scripts/run_bridge.sh (or opgta6.sim) first")
        self.last_key: int | None = None
        self.latest = None  # 最後讀到的一張（可能是重複內容）
        self.done = False

    def get(self, timeout_s: float) -> tuple[np.ndarray, float, dict | None] | None:
        """優先回傳內容有更新的影格；等到期限還沒有（車停著、畫面完全靜止）就回傳最新那張重複的
        （時間用擷取時間）。不這樣做的話，靜止畫面會讓 openpilot 收不到影像。"""
        deadline = time.monotonic() + timeout_s
        while True:
            f = self.r.read_latest()
            if f is not None:
                self.latest = f
                key = f.t_source_ns or f.t_capture_ns
                if key != self.last_key:
                    self.last_key = key
                    return f.data, key / 1e9, None
            if time.monotonic() >= deadline:
                if self.latest is None or not self.r.writer_alive(1.0):
                    return None
                return self.latest.data, self.latest.t_capture_ns / 1e9, None
            time.sleep(0.002)


class ReplayFrames:
    """錄影回放，以 20 Hz 播放。

    opbridge 自己的錄影（--record：frames.mp4 + frames.jsonl 內含當時的車速／偏航率）→ 直接用紀錄的運動，
    同一段畫面可重複做 A/B（遮罩、焦距、俯仰）；舊的 logs/drive_*（frames.mkv）→ 以播放時間重算光流。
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
    """過場（電影黑邊）：上下 4% 幾乎全黑（NV12 黑 = 16）、中間有畫面。與 perception.py 相同的門檻。"""
    h = y.shape[0]
    b = max(1, int(h * 0.04))
    top, bot, mid = y[:b:2, ::8], y[h - b::2, ::8], y[h // 3: 2 * h // 3: 8, ::8]
    return bool(top.mean() < 22 and top.std() < 3 and bot.mean() < 22 and bot.std() < 3 and mid.mean() > 30)

