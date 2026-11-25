"""跨模組共用的資料型別。"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol

import numpy as np

from .protocol import FMT_BGR24, FMT_NV12


@dataclass
class Frame:
    """一張影格。NV12 時 data 形狀為 (h*3//2, w)；BGR24 時為 (h, w, 3)。"""

    seq: int
    t_capture_ns: int
    width: int
    height: int
    fmt: int
    data: np.ndarray
    source: str = ""
    frame_index: int = 0
    t_source_ns: int = 0  # 來源時間（模擬器＝遊戲渲染時刻；未知則 0）
    _bgr: np.ndarray | None = field(default=None, repr=False)

    def bgr(self) -> np.ndarray:
        """取得 BGR 影像（快取）。"""
        if self._bgr is None:
            if self.fmt == FMT_BGR24:
                self._bgr = self.data
            elif self.fmt == FMT_NV12:
                import cv2

                self._bgr = cv2.cvtColor(self.data, cv2.COLOR_YUV2BGR_NV12)
            else:
                raise ValueError(f"未知影格格式 {self.fmt}")
        return self._bgr

    def gray(self) -> np.ndarray:
        """取得灰階影像（NV12 直接回傳 Y 平面，不複製）。"""
        if self.fmt == FMT_NV12:
            return self.data[: self.height]
        import cv2

        return cv2.cvtColor(self.bgr(), cv2.COLOR_BGR2GRAY)

    def nv12(self) -> np.ndarray:
        """取得 NV12（BGR 來源會轉換）。"""
        if self.fmt == FMT_NV12:
            return self.data
        return bgr_to_nv12(self.bgr())


def bgr_to_nv12(bgr: np.ndarray) -> np.ndarray:
    """BGR → NV12（寬高須為偶數）。"""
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
    """影像來源介面：Remote Play（共享記憶體）、鏡頭、影片檔、模擬器。"""

    name: str

    def start(self) -> None: ...

    def read(self, timeout_s: float = 0.1) -> Frame | None:
        """回傳比上次更新的一張影格；逾時回傳 None。"""
        ...

    def stop(self) -> None: ...


@dataclass
class Plan:
    """感知層每張影格輸出的駕駛計畫。座標：自車座標系，x 向前、y 向左（公尺），曲率左轉為正。"""

    t_capture_ns: int
    valid: bool = False
    # 橫向
    curvature: float | None = None  # 期望行駛曲率 1/m（左正）
    path_xy: np.ndarray | None = None  # (N, 2) 期望路徑
    lateral_offset_m: float | None = None  # 車道中心相對自車的橫向位置（左正）
    heading_err_rad: float | None = None  # 路線方向相對車頭（左正）
    # 縱向
    v_est: float | None = None  # 估計車速 m/s
    target_speed: float | None = None  # 感知建議的速度上限 m/s
    lead_dist_m: float | None = None
    lead_ttc_s: float | None = None
    emergency_brake: bool = False
    stop_request: bool = False
    confidence: float = 0.0
    sources: list[str] = field(default_factory=list)
    debug: dict[str, Any] = field(default_factory=dict)
