"""螢幕校正（鏡頭版）：ArUco 標記 → 單應性矩陣 → 乾淨的「螢幕畫面」。

鏡頭拍電視時，電視畫面在鏡頭影像裡是一個歪斜的四邊形。電視邊框外貼四個 ArUco 標記
（DICT_4X4_50；ID 0=左上 TL、1=右上 TR、2=右下 BR、3=左下 BL），用它們求出
「鏡頭像素 → 螢幕像素」的單應性矩陣 H，把電視畫面拉正成 1280×720 的 BGR 影格給感知模組用；
反方向（`screen_to_camera`）則把感知結果畫回鏡頭畫面（comma 風格的擋風玻璃疊圖）。

幾何
----
- 每個標記取「內角」（最靠近電視畫面的那個角：TL 標記的右下角、TR 的左下角、BR 的左上角、
  BL 的右上角），再加上「內角 → 畫面角落」的偏移（mm，往畫面內為正，x 向右、y 向下）。
  偏移在該標記自己的平面座標裡計算（用標記四角求的局部單應性外插），所以有透視也正確。
- 兩種貼法的預設偏移（q = 標記外的白邊寬 = 標記邊長 / 6，跟 tools/make_markers.py 一致）：
  - `corner`：紙片內角頂住畫面角落、斜放在角落外 → (q, q)。
  - `side`：紙片放在畫面左右兩側，上（下）緣跟畫面上（下）緣切齊 → (q, -(s + q))。
    16:9 鏡頭拍 16:9 電視時，`side` 只需要多留水平空間，電視可以拍得比較大。
- 也可以用手動 4 點校正（`set_manual_corners`）：直接點畫面四角；若同時看得到標記，
  會反推每個標記的精確偏移（`marker_offsets_mm`），之後只靠標記就能重建。
- 像素慣例：像素中心在整數座標，所以畫面左上角邊緣是 (-0.5, -0.5)、右下角是 (W-0.5, H-0.5)；
  ArUco 回傳的角點也是同一慣例。正規化座標 (0, 0)～(1, 1) 對應畫面四邊的邊緣。

狀態
----
- searching：還沒有任何估計。
- acquiring：四個標記都看得到，正在累積穩定的影格（輸出用已累積影格的中位數）。
- locked：連續 `lock_frames` 張穩定（最大偏差 < `stable_px`）後取中位數鎖定；之後每
  `revalidate_every` 張重新偵測一次，標記位置跟鎖定時的參考位置差（重投影誤差，鏡頭像素，
  各標記取中位數）連續 `motion_confirm` 次超過 `motion_px` 就判定鏡頭移動（`moved=True`），
  `auto_relock` 時自動重新鎖定。標記暫時被擋住不影響鎖定。

前處理（都可選）
----------------
- 鏡頭畸變：載入 tools/calibrate_camera.py 存的內參 JSON；畸變校正和單應性合成一次 remap，
  只重新取樣一次（比較不糊）。
- 抗摩爾紋：warp 前先做 Gaussian 模糊（σ≈0.8 px）。
- 亮度正規化（對抗自動曝光／白平衡）：每個通道取百分位數 (lo, hi)，線性映射到參考值，
  增益做指數平滑並限制範圍。參考值預設是固定目標，也可以用 `set_photometric_reference` 指定。
  注意：百分位數分不出「曝光變了」和「畫面內容變了」（白天↔夜晚），增益範圍要保守。
"""

from __future__ import annotations

import json
import logging
import math
import time
from collections import deque
from dataclasses import asdict, dataclass, field, fields, replace
from datetime import datetime
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from ..protocol import FMT_BGR24
from ..types import Frame, FrameSource

__all__ = [
    "ACQUIRING",
    "INNER_CORNER",
    "LOCKED",
    "ROLE_NAMES",
    "SEARCHING",
    "LensIntrinsics",
    "RectifiedSource",
    "RectifierConfig",
    "RectifyResult",
    "ScreenRectifier",
    "apply_homography",
    "aruco_dictionary",
    "homography_from_4",
    "marker_modules",
    "quad_is_valid",
]

log = logging.getLogger(__name__)

ROLE_NAMES = ("TL", "TR", "BR", "BL")
# 每個角色的「內角」在 ArUco 角點順序（標記自己的左上、右上、右下、左下）中的索引
INNER_CORNER = (2, 3, 0, 1)
# 內角 → 畫面角落「往畫面內」的方向（螢幕座標 x 向右、y 向下）
INWARD_SIGN = np.array([[1.0, 1.0], [-1.0, 1.0], [-1.0, -1.0], [1.0, -1.0]])

SEARCHING = "searching"
ACQUIRING = "acquiring"
LOCKED = "locked"

LAYOUTS = ("corner", "side")
PHOTOMETRIC_MODES = ("none", "percentile")
QUIET_ZONE_MODULES = 1.0  # tools/make_markers.py 在黑框外留的白邊（單位：模組）

_INTERP = {"nearest": cv2.INTER_NEAREST, "linear": cv2.INTER_LINEAR, "cubic": cv2.INTER_CUBIC}
_UNDIST_CRITERIA = (cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 40, 1e-9)
_DICT_CACHE: dict[str, Any] = {}


# ---------------------------------------------------------------------------
# 小工具
# ---------------------------------------------------------------------------


def aruco_dictionary(name: str) -> Any:
    """'DICT_4X4_50'（或 '4X4_50'）→ cv2.aruco.Dictionary。"""
    key = name.strip().upper()
    if not key.startswith("DICT_"):
        key = "DICT_" + key
    if key not in _DICT_CACHE:
        if not hasattr(cv2.aruco, key):
            raise ValueError(f"未知的 ArUco 字典：{name}")
        _DICT_CACHE[key] = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, key))
    return _DICT_CACHE[key]


def marker_modules(dictionary: Any) -> int:
    """標記每邊幾格（資料位元 + 兩側各 1 格黑框）；4x4 → 6。"""
    return int(dictionary.markerSize) + 2


def _normalize_pts(p: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    c = p.mean(axis=0)
    d = np.sqrt(((p - c) ** 2).sum(axis=1)).mean()
    s = math.sqrt(2.0) / d if d > 1e-12 else 1.0
    T = np.array([[s, 0.0, -s * c[0]], [0.0, s, -s * c[1]], [0.0, 0.0, 1.0]])
    return (p - c) * s, T


def homography_from_4(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    """4 對點的精確單應性（float64，Hartley 正規化 DLT）：dst ~ H · src。"""
    src = np.asarray(src, np.float64).reshape(4, 2)
    dst = np.asarray(dst, np.float64).reshape(4, 2)
    ps, Ts = _normalize_pts(src)
    pd, Td = _normalize_pts(dst)
    A = np.zeros((8, 8))
    b = np.zeros(8)
    for i, ((x, y), (u, v)) in enumerate(zip(ps, pd, strict=True)):
        A[2 * i] = [x, y, 1, 0, 0, 0, -u * x, -u * y]
        A[2 * i + 1] = [0, 0, 0, x, y, 1, -v * x, -v * y]
        b[2 * i], b[2 * i + 1] = u, v
    h = np.linalg.solve(A, b)
    Hn = np.append(h, 1.0).reshape(3, 3)
    H = np.linalg.inv(Td) @ Hn @ Ts
    return H / H[2, 2]


def apply_homography(H: np.ndarray, pts: np.ndarray) -> np.ndarray:
    """(N, 2) 點套用 3×3 單應性。"""
    p = np.asarray(pts, np.float64).reshape(-1, 2)
    q = p @ H[:, :2].T + H[:, 2]
    return q[:, :2] / q[:, 2:3]


def quad_is_valid(quad: np.ndarray, min_area: float = 0.0) -> bool:
    """TL、TR、BR、BL 順序（影像座標 y 向下時為順時針）的凸四邊形，且面積 ≥ min_area。"""
    q = np.asarray(quad, np.float64).reshape(4, 2)
    if not np.all(np.isfinite(q)):
        return False
    e = np.roll(q, -1, axis=0) - q
    en = np.roll(e, -1, axis=0)
    cross = e[:, 0] * en[:, 1] - e[:, 1] * en[:, 0]
    if not np.all(cross > 0):
        return False
    area = 0.5 * float(np.sum(q[:, 0] * np.roll(q[:, 1], -1) - np.roll(q[:, 0], -1) * q[:, 1]))
    return area >= min_area


def _as_points(points: Any) -> tuple[np.ndarray, tuple[int, ...]]:
    a = np.asarray(points, dtype=np.float64)
    if a.shape[-1] != 2:
        raise ValueError(f"點的最後一維必須是 2，收到形狀 {a.shape}")
    return a.reshape(-1, 2), a.shape


def _channel_percentiles(img: np.ndarray, p_lo: float, p_hi: float) -> tuple[np.ndarray, np.ndarray]:
    """每個通道的百分位數（以直方圖計算，解析度 1 階）。"""
    lo = np.empty(3)
    hi = np.empty(3)
    for c in range(3):
        hist = np.bincount(img[..., c].ravel(), minlength=256).astype(np.float64)
        cdf = np.cumsum(hist)
        cdf /= max(cdf[-1], 1.0)
        lo[c] = float(np.searchsorted(cdf, p_lo / 100.0))
        hi[c] = float(np.searchsorted(cdf, p_hi / 100.0))
    return lo, hi


# ---------------------------------------------------------------------------
# 設定與資料型別
# ---------------------------------------------------------------------------


@dataclass
class RectifierConfig:
    """ScreenRectifier 設定。偏移與標記尺寸單位為 mm。"""

    out_size: tuple[int, int] = (1280, 720)
    # 標記
    aruco_dict: str = "DICT_4X4_50"
    marker_ids: tuple[int, int, int, int] = (0, 1, 2, 3)  # TL、TR、BR、BL
    marker_size_mm: float = 60.0  # 黑框外緣邊長
    layout: str = "corner"  # "corner" | "side"（決定預設偏移）
    offset_mm: tuple[float, float] | None = None  # 全部標記共用的偏移；None = 依 layout
    marker_offsets_mm: dict[str, tuple[float, float]] = field(default_factory=dict)  # "TL" → 個別偏移
    auto_orient: bool = True  # 標記貼歪 90°/180° 時自動轉正（需看得到 ≥3 個）
    # 鎖定與驗證
    lock_frames: int = 15
    stable_px: float = 1.5
    revalidate_every: int = 5
    motion_px: float = 2.0
    motion_confirm: int = 2
    auto_relock: bool = True
    min_quad_area_frac: float = 0.02  # 畫面四邊形最少要占鏡頭影像的比例
    # 前處理
    blur_sigma: float = 0.8  # 0 = 關閉
    photometric: str = "none"  # "none" | "percentile"
    photo_percentiles: tuple[float, float] = (1.0, 99.0)
    photo_target: tuple[float, float] = (8.0, 247.0)
    photo_alpha: float = 0.15
    photo_gain_range: tuple[float, float] = (0.5, 4.0)
    interpolation: str = "linear"  # "nearest" | "linear" | "cubic"

    def __post_init__(self) -> None:
        if self.layout not in LAYOUTS:
            raise ValueError(f"layout 必須是 {LAYOUTS} 之一，收到 {self.layout!r}")
        if self.photometric not in PHOTOMETRIC_MODES:
            raise ValueError(f"photometric 必須是 {PHOTOMETRIC_MODES} 之一，收到 {self.photometric!r}")
        if self.interpolation not in _INTERP:
            raise ValueError(f"interpolation 必須是 {tuple(_INTERP)} 之一")
        if len(set(self.marker_ids)) != 4:
            raise ValueError("marker_ids 必須是 4 個不同的 ID（TL、TR、BR、BL）")
        bad = set(self.marker_offsets_mm) - set(ROLE_NAMES)
        if bad:
            raise ValueError(f"marker_offsets_mm 的鍵必須是 {ROLE_NAMES}，收到 {sorted(bad)}")

    @property
    def modules(self) -> int:
        return marker_modules(aruco_dictionary(self.aruco_dict))

    def quiet_zone_mm(self) -> float:
        """make_markers 印的白邊寬（= 一格模組）。"""
        return self.marker_size_mm / self.modules * QUIET_ZONE_MODULES

    def default_offset_mm(self) -> tuple[float, float]:
        if self.offset_mm is not None:
            return float(self.offset_mm[0]), float(self.offset_mm[1])
        q, s = self.quiet_zone_mm(), self.marker_size_mm
        if self.layout == "side":
            return q, -(s + q)
        return q, q

    def offset_for(self, role: int) -> np.ndarray:
        o = self.marker_offsets_mm.get(ROLE_NAMES[role])
        return np.array(o if o is not None else self.default_offset_mm(), np.float64)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        for k, v in list(d.items()):
            if isinstance(v, tuple):
                d[k] = list(v)
        d["marker_offsets_mm"] = {k: [float(x) for x in v] for k, v in self.marker_offsets_mm.items()}
        return d

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> RectifierConfig:
        known = {f.name for f in fields(cls)}
        kw: dict[str, Any] = {}
        for k, v in d.items():
            if k not in known:
                continue
            if k == "marker_offsets_mm":
                v = {str(r): (float(x[0]), float(x[1])) for r, x in (v or {}).items()}
            elif k == "offset_mm":
                v = None if v is None else (float(v[0]), float(v[1]))
            elif isinstance(v, list):
                v = tuple(v)
            kw[k] = v
        return cls(**kw)


@dataclass
class LensIntrinsics:
    """鏡頭內參（tools/calibrate_camera.py 產生）。K 為 3×3，dist 為 OpenCV 畸變係數。"""

    K: np.ndarray
    dist: np.ndarray
    image_size: tuple[int, int]
    rms_px: float | None = None
    meta: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.K = np.asarray(self.K, np.float64).reshape(3, 3)
        self.dist = np.asarray(self.dist, np.float64).reshape(-1)
        self.image_size = (int(self.image_size[0]), int(self.image_size[1]))

    def for_size(self, size: tuple[int, int]) -> LensIntrinsics:
        """換算到另一個影像大小（長寬比必須相同，例如 1920×1080 → 1280×720）。"""
        w, h = int(size[0]), int(size[1])
        w0, h0 = self.image_size
        if (w, h) == (w0, h0):
            return self
        sx, sy = w / w0, h / h0
        if abs(sx - sy) > 0.01 * max(sx, sy):
            raise ValueError(f"內參是 {w0}x{h0}，影像是 {w}x{h}：長寬比不同，不能直接換算")
        K = self.K.copy()
        K[0, 0] *= sx
        K[0, 1] *= sx
        K[1, 1] *= sy
        K[0, 2] = sx * (self.K[0, 2] + 0.5) - 0.5  # 像素中心慣例
        K[1, 2] = sy * (self.K[1, 2] + 0.5) - 0.5
        return LensIntrinsics(K, self.dist.copy(), (w, h), self.rms_px, dict(self.meta))

    @property
    def fov_deg(self) -> tuple[float, float]:
        """(水平, 垂直) 視角（度）。"""
        fx, fy, cx, cy = self.K[0, 0], self.K[1, 1], self.K[0, 2], self.K[1, 2]
        w, h = self.image_size
        hf = math.atan((cx + 0.5) / fx) + math.atan((w - 0.5 - cx) / fx)
        vf = math.atan((cy + 0.5) / fy) + math.atan((h - 0.5 - cy) / fy)
        return math.degrees(hf), math.degrees(vf)

    def to_dict(self) -> dict[str, Any]:
        hf, vf = self.fov_deg
        d: dict[str, Any] = {
            "kind": "opgta6.lens_intrinsics",
            "version": 1,
            "image_size": list(self.image_size),
            "K": self.K.tolist(),
            "dist": self.dist.tolist(),
            "rms_px": self.rms_px,
            "hfov_deg": round(hf, 3),
            "vfov_deg": round(vf, 3),
        }
        if self.meta:
            d["meta"] = self.meta
        return d

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> LensIntrinsics:
        return cls(d["K"], d["dist"], tuple(d["image_size"]), d.get("rms_px"), dict(d.get("meta") or {}))

    def save(self, path: str | Path) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(self.to_dict(), indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> LensIntrinsics:
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


@dataclass
class RectifyResult:
    """ScreenRectifier.process() 的結果。座標：原始鏡頭像素（未做畸變校正）。"""

    frame: Frame | None  # 校正後的螢幕影格；還沒有單應性時為 None
    state: str  # searching | acquiring | locked
    locked: bool
    moved: bool  # 偵測到鏡頭移動且尚未重新鎖定（目前的單應性可能不準）
    homography: np.ndarray | None  # 未畸變鏡頭像素 → 螢幕像素
    corners_cam: np.ndarray | None  # (4, 2) 畫面四角 TL、TR、BR、BL
    markers: dict[int, np.ndarray]  # 角色 0..3 → (4, 2) 本張偵測到的標記角點（已轉正）
    detected: bool  # 本張有沒有跑標記偵測
    reproj_err_px: float | None  # 最近一次驗證：標記位置與鎖定參考的差（各標記中位數）
    lock_progress: float  # 0..1
    mode: str  # "markers" | "manual"
    camera_size: tuple[int, int]
    photo_gain: np.ndarray | None = None
    photo_offset: np.ndarray | None = None
    t_process_ms: float = 0.0
    note: str = ""


# ---------------------------------------------------------------------------
# ScreenRectifier
# ---------------------------------------------------------------------------


class ScreenRectifier:
    """ArUco 標記 → 鏡頭到螢幕的單應性 → 校正後的螢幕影格。

        rect = ScreenRectifier(RectifierConfig(marker_size_mm=60))
        res = rect.process(camera_frame)      # RectifyResult；res.frame 是 1280×720 螢幕影格
        uv = rect.screen_to_camera([[640, 360]])
        rect.draw(debug_img, res)
        rect.save("configs/screen_calib.json")
    """

    def __init__(self, config: RectifierConfig | None = None, intrinsics: LensIntrinsics | None = None) -> None:
        self.config = config or RectifierConfig()
        self.intrinsics = intrinsics
        self._dictionary = aruco_dictionary(self.config.aruco_dict)
        params = cv2.aruco.DetectorParameters()
        params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
        self._detector = cv2.aruco.ArucoDetector(self._dictionary, params)
        self._id_to_role = {int(i): r for r, i in enumerate(self.config.marker_ids)}
        self.mode = "markers"
        self.lock_count = 0
        self.motion_events = 0
        self._cam_size: tuple[int, int] | None = None
        self._K: np.ndarray | None = None
        self._dist: np.ndarray | None = None
        self._orient_shift: dict[int, int] = {}
        self._photo_ref: tuple[np.ndarray, np.ndarray] | None = None
        self._note = ""
        self._clear_geometry()
        self._clear_tracking()

    # ---- 狀態 ----

    def _clear_geometry(self) -> None:
        self._H: np.ndarray | None = None
        self._Hinv: np.ndarray | None = None
        self._corners_u: np.ndarray | None = None
        self._corners_raw: np.ndarray | None = None
        self._maps: tuple[np.ndarray, np.ndarray] | None = None
        self._photo_gain: np.ndarray | None = None
        self._photo_offset: np.ndarray | None = None

    def _clear_tracking(self) -> None:
        self._state = SEARCHING
        self._buf: deque[tuple[np.ndarray, dict[int, np.ndarray]]] = deque(maxlen=max(1, self.config.lock_frames))
        self._outliers = 0
        self._ref: dict[int, np.ndarray] = {}
        self._moved = False
        self._suspect = 0
        self._force_detect = False
        self._reproj: float | None = None
        self._frame_no = 0
        self._last_detect_no = -(10**9)

    @property
    def state(self) -> str:
        return self._state

    @property
    def locked(self) -> bool:
        return self._state == LOCKED

    @property
    def moved(self) -> bool:
        return self._moved

    @property
    def homography(self) -> np.ndarray | None:
        """未畸變鏡頭像素 → 螢幕像素（沒有內參時就是原始鏡頭像素）。"""
        return None if self._H is None else self._H.copy()

    @property
    def corners_cam(self) -> np.ndarray | None:
        """畫面四角（原始鏡頭像素，TL、TR、BR、BL）。"""
        return None if self._corners_raw is None else self._corners_raw.copy()

    @property
    def reference_markers(self) -> dict[int, np.ndarray]:
        return {r: m.copy() for r, m in self._ref.items()}

    @property
    def lock_progress(self) -> float:
        if self._state == LOCKED:
            return 1.0
        return min(1.0, len(self._buf) / max(1, self.config.lock_frames))

    # ---- 主流程 ----

    def process(self, frame: Frame | np.ndarray, *, detect: bool | None = None) -> RectifyResult:
        """處理一張鏡頭影格。detect=None 依狀態決定要不要跑標記偵測。"""
        t0 = time.perf_counter()
        if isinstance(frame, Frame):
            img = frame.bgr()
            seq, t_cap, fidx = frame.seq, frame.t_capture_ns, frame.frame_index
        else:
            img = np.asarray(frame)
            seq, t_cap, fidx = self._frame_no + 1, time.monotonic_ns(), self._frame_no + 1
        if img.ndim == 2:
            img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        self._note = ""
        self._ensure_camera_size((img.shape[1], img.shape[0]))
        self._frame_no += 1

        markers: dict[int, np.ndarray] = {}
        do_detect = self._should_detect() if detect is None else bool(detect)
        if do_detect:
            markers = self.detect_markers(img)
            self._last_detect_no = self._frame_no
            self._update(markers)

        out_frame = None
        if self._H is not None:
            out = self._warp(img)
            if self.config.photometric == "percentile":
                out = self._apply_photometric(out)
            w, h = self.config.out_size
            out_frame = Frame(seq=seq, t_capture_ns=t_cap, width=w, height=h, fmt=FMT_BGR24, data=out,
                              source="camera-rectified", frame_index=fidx)
        return RectifyResult(
            frame=out_frame,
            state=self._state,
            locked=self._state == LOCKED,
            moved=self._moved,
            homography=self.homography,
            corners_cam=self.corners_cam,
            markers=markers,
            detected=do_detect,
            reproj_err_px=self._reproj,
            lock_progress=self.lock_progress,
            mode=self.mode,
            camera_size=self._cam_size or (img.shape[1], img.shape[0]),
            photo_gain=None if self._photo_gain is None else self._photo_gain.copy(),
            photo_offset=None if self._photo_offset is None else self._photo_offset.copy(),
            t_process_ms=(time.perf_counter() - t0) * 1e3,
            note=self._note,
        )

    def rectify(self, frame: Frame | np.ndarray) -> Frame | None:
        """process() 的簡寫：只回傳校正後影格。"""
        return self.process(frame).frame

    def _should_detect(self) -> bool:
        if self._state != LOCKED:
            return True
        if not self._ref:  # 手動校正、沒有參考標記：偵測也沒用
            return False
        if self._moved and not self.config.auto_relock:
            return False
        if self._force_detect:
            return True
        return self._frame_no - self._last_detect_no >= max(1, self.config.revalidate_every)

    def _update(self, markers: dict[int, np.ndarray]) -> None:
        corners_u = self._corners_from_markers_u(markers) if len(markers) == 4 else None
        if self._state == LOCKED:
            self._revalidate(markers, corners_u)
        else:
            self._acquire(markers, corners_u)

    def _acquire(self, markers: dict[int, np.ndarray], corners_u: np.ndarray | None) -> None:
        if corners_u is None:
            return
        cfg = self.config
        if self._buf:
            med = np.median(np.stack([b[0] for b in self._buf]), axis=0)
            if float(np.abs(corners_u - med).max()) > cfg.stable_px:
                self._outliers += 1
                if self._outliers < 2:  # 單張離群值（雜訊、手擋到）先忽略
                    return
                self._buf.clear()  # 連續兩張都不一樣：鏡頭真的換位置了，重新累積
        self._outliers = 0
        self._buf.append((corners_u.copy(), {r: m.copy() for r, m in markers.items()}))
        self._state = ACQUIRING
        self._set_corners(np.median(np.stack([b[0] for b in self._buf]), axis=0))
        if len(self._buf) >= max(1, cfg.lock_frames):
            self._lock_from_buffer()

    def _lock_from_buffer(self) -> None:
        corners_u = np.median(np.stack([b[0] for b in self._buf]), axis=0)
        ref = {r: np.median(np.stack([b[1][r] for b in self._buf]), axis=0) for r in range(4)}
        self._lock(corners_u, ref)

    def _lock(self, corners_u: np.ndarray, ref: dict[int, np.ndarray]) -> None:
        self._set_corners(corners_u)
        self._ref = {int(r): np.asarray(m, np.float64).reshape(4, 2).copy() for r, m in ref.items()}
        self._state = LOCKED
        self._moved = False
        self._suspect = 0
        self._force_detect = False
        self._buf.clear()
        self._outliers = 0
        self.lock_count += 1

    def _revalidate(self, markers: dict[int, np.ndarray], corners_u: np.ndarray | None) -> None:
        if not self._ref:
            return
        errs = [float(np.linalg.norm(markers[r] - self._ref[r], axis=1).mean()) for r in markers if r in self._ref]
        if not errs:  # 標記都被擋住：維持鎖定，下一輪再驗證
            self._force_detect = False
            return
        err = float(np.median(errs))
        self._reproj = err
        cfg = self.config
        if err <= cfg.motion_px:
            self._suspect = 0
            self._force_detect = False
            return
        self._suspect += 1
        self._force_detect = True  # 可疑：下一張馬上再驗證
        if self._suspect < max(1, cfg.motion_confirm):
            return
        # 確認鏡頭移動
        self._suspect = 0
        self._force_detect = False
        self._moved = True
        self.motion_events += 1
        self._note = f"camera moved ({err:.1f}px)"
        log.info("偵測到鏡頭移動：重投影誤差 %.2f px", err)
        if not cfg.auto_relock:
            return
        self._ref = {}
        self._buf.clear()
        self._outliers = 0
        self._state = SEARCHING
        if corners_u is not None:
            self._acquire(markers, corners_u)  # 先用本張的即時估計，同時開始重新累積

    # ---- 標記 ----

    def detect_markers(self, img: np.ndarray) -> dict[int, np.ndarray]:
        """偵測四個角色的標記。回傳 角色(0..3) → (4, 2) 原始鏡頭像素角點，已依螢幕方向轉正
        （索引 0 是標記在螢幕上的左上角）。同一個 ID 出現多次時，取最接近參考位置或最大的。"""
        gray = img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        corners, ids, _ = self._detector.detectMarkers(gray)
        if ids is None or len(ids) == 0:
            return {}
        cands: dict[int, list[np.ndarray]] = {}
        for c, i in zip(corners, np.asarray(ids).reshape(-1), strict=True):
            role = self._id_to_role.get(int(i))
            if role is not None:
                cands.setdefault(role, []).append(np.asarray(c, np.float64).reshape(4, 2))
        out: dict[int, np.ndarray] = {}
        for role, cs in cands.items():
            if len(cs) == 1:
                out[role] = cs[0]
                continue
            ref = self._ref.get(role)
            if ref is not None:
                out[role] = min(cs, key=lambda m: float(np.linalg.norm(m.mean(0) - ref.mean(0))))
            else:
                out[role] = max(cs, key=lambda m: float(cv2.arcLength(m.astype(np.float32), True)))
        if self.config.auto_orient and len(out) >= 3:
            centroid = np.mean([m.mean(axis=0) for m in out.values()], axis=0)
            for role, m in out.items():
                k = int(np.argmin(np.linalg.norm(m - centroid, axis=1)))
                self._orient_shift[role] = (k - INNER_CORNER[role]) % 4
        for role in list(out):
            s = self._orient_shift.get(role, 0)
            if s:
                out[role] = np.roll(out[role], -s, axis=0)
        return out

    def _local_square(self) -> np.ndarray:
        s = float(self.config.marker_size_mm)
        return np.array([[0.0, 0.0], [s, 0.0], [s, s], [0.0, s]])

    def _picture_corner_u(self, role: int, marker_u: np.ndarray) -> np.ndarray:
        local = self._local_square()
        Hm = homography_from_4(local, marker_u)
        p = local[INNER_CORNER[role]] + INWARD_SIGN[role] * self.config.offset_for(role)
        return apply_homography(Hm, p)[0]

    def _corners_from_markers_u(self, markers: dict[int, np.ndarray]) -> np.ndarray | None:
        if any(r not in markers for r in range(4)):
            return None
        q = np.array([self._picture_corner_u(r, self._undistort(markers[r])) for r in range(4)])
        w, h = self._cam_size or (1, 1)
        if not quad_is_valid(q, self.config.min_quad_area_frac * w * h):
            return None
        return q

    def estimate_corners(self, markers: dict[int, np.ndarray]) -> np.ndarray | None:
        """四個標記 → 畫面四角（原始鏡頭像素）；看不到全部或形狀不合理回傳 None。"""
        q = self._corners_from_markers_u(markers)
        return None if q is None else self._distort(q)

    def _offset_from_corner(self, role: int, marker_u: np.ndarray, corner_u: np.ndarray) -> tuple[float, float]:
        local = self._local_square()
        Hm = homography_from_4(local, marker_u)
        p = apply_homography(np.linalg.inv(Hm), corner_u)[0]
        o = (p - local[INNER_CORNER[role]]) * INWARD_SIGN[role]
        return float(o[0]), float(o[1])

    # ---- 鎖定控制 ----

    def lock(self) -> bool:
        """立刻鎖定（用目前累積影格的中位數）。沒有估計時回傳 False。"""
        if self._state == LOCKED:
            return True
        if self._buf:
            self._lock_from_buffer()
            return True
        return False

    def unlock(self) -> None:
        """解除鎖定、重新搜尋標記。保留目前的單應性讓輸出不中斷，直到有新的估計。"""
        self._clear_tracking()
        if self.mode == "manual":
            self.mode = "markers"

    def reset(self) -> None:
        """全部重來（含單應性、標記方向、亮度正規化狀態）。不清除設定中的偏移校正。"""
        self._clear_tracking()
        self._clear_geometry()
        self._orient_shift.clear()
        self.mode = "markers"

    def set_manual_corners(
        self, corners_cam: Any, image: np.ndarray | None = None, *, calibrate_offsets: bool = True
    ) -> dict[str, tuple[float, float]]:
        """手動 4 點校正：corners_cam 是原始鏡頭像素的畫面四角（TL、TR、BR、BL）。

        給 image 且看得到標記時：記下標記參考位置（之後可偵測鏡頭移動），並在 calibrate_offsets
        時反推每個看得到的標記的偏移，寫進 config.marker_offsets_mm。回傳求得的偏移。
        """
        q_raw = np.asarray(corners_cam, np.float64).reshape(4, 2)
        if image is not None:
            self._ensure_camera_size((image.shape[1], image.shape[0]))
        if self._cam_size is None:
            raise RuntimeError("還不知道鏡頭影像大小：請提供 image，或先 process() 一張影格")
        q_u = self._undistort(q_raw)
        if not quad_is_valid(q_u):
            raise ValueError("四個點必須依 左上、右上、右下、左下 的順序點選，並構成凸四邊形")
        offsets: dict[str, tuple[float, float]] = {}
        ref: dict[int, np.ndarray] = {}
        if image is not None:
            markers = self.detect_markers(image)
            for role, m in markers.items():
                ref[role] = m
                if calibrate_offsets:
                    offsets[ROLE_NAMES[role]] = self._offset_from_corner(role, self._undistort(m), q_u[role])
            self.config.marker_offsets_mm.update(offsets)
        self._clear_tracking()
        self.mode = "markers" if len(ref) == 4 else "manual"
        self._lock(q_u, ref)
        return offsets

    # ---- 座標轉換 ----

    def _screen_rect(self) -> np.ndarray:
        w, h = self.config.out_size
        return np.array([[-0.5, -0.5], [w - 0.5, -0.5], [w - 0.5, h - 0.5], [-0.5, h - 0.5]])

    def _set_corners(self, corners_u: np.ndarray) -> None:
        self._corners_u = np.asarray(corners_u, np.float64).reshape(4, 2).copy()
        self._H = homography_from_4(self._corners_u, self._screen_rect())
        self._Hinv = np.linalg.inv(self._H)
        self._corners_raw = self._distort(self._corners_u)
        self._maps = None

    def _undistort(self, pts: np.ndarray) -> np.ndarray:
        p = np.asarray(pts, np.float64).reshape(-1, 2)
        if self._K is None:
            return p.copy()
        out = cv2.undistortPoints(p.reshape(-1, 1, 2), self._K, self._dist, P=self._K, criteria=_UNDIST_CRITERIA)
        return out.reshape(-1, 2)

    def _distort(self, pts: np.ndarray) -> np.ndarray:
        p = np.asarray(pts, np.float64).reshape(-1, 2)
        if self._K is None:
            return p.copy()
        n = np.column_stack([p, np.ones(len(p))]) @ np.linalg.inv(self._K).T
        obj = np.column_stack([n[:, :2] / n[:, 2:3], np.ones(len(p))])
        img, _ = cv2.projectPoints(obj, np.zeros(3), np.zeros(3), self._K, self._dist)
        return img.reshape(-1, 2)

    def screen_to_camera(self, points: Any, *, normalized: bool = False) -> np.ndarray:
        """螢幕座標 → 原始鏡頭像素（疊圖用）。normalized=True 時輸入是 0..1 正規化座標。
        輸入形狀 (2,)、(N, 2) 或 (N, 1, 2)，輸出同形狀。"""
        if self._Hinv is None:
            raise RuntimeError("還沒有單應性：尚未偵測到四個標記，也沒有載入校正")
        p, shape = _as_points(points)
        if normalized:
            p = p * np.asarray(self.config.out_size, np.float64) - 0.5
        return self._distort(apply_homography(self._Hinv, p)).reshape(shape)

    def camera_to_screen(self, points: Any, *, normalized: bool = False) -> np.ndarray:
        """原始鏡頭像素 → 螢幕座標（normalized=True 時輸出 0..1）。"""
        if self._H is None:
            raise RuntimeError("還沒有單應性：尚未偵測到四個標記，也沒有載入校正")
        p, shape = _as_points(points)
        s = apply_homography(self._H, self._undistort(p))
        if normalized:
            s = (s + 0.5) / np.asarray(self.config.out_size, np.float64)
        return s.reshape(shape)

    # ---- 影像 ----

    def _ensure_camera_size(self, size: tuple[int, int]) -> None:
        size = (int(size[0]), int(size[1]))
        if self._cam_size == size:
            return
        if self._cam_size is not None:
            log.warning("鏡頭影像大小改變 %s → %s：校正失效，重新搜尋", self._cam_size, size)
            self.reset()
            self._note = "camera size changed"
        self._cam_size = size
        self._K = self._dist = None
        if self.intrinsics is not None:
            intr = self.intrinsics.for_size(size)
            self._K, self._dist = intr.K.copy(), intr.dist.copy()
        self._maps = None

    def _warp(self, img: np.ndarray) -> np.ndarray:
        cfg = self.config
        src = cv2.GaussianBlur(img, (0, 0), cfg.blur_sigma) if cfg.blur_sigma > 0 else img
        w, h = cfg.out_size
        interp = _INTERP[cfg.interpolation]
        if self._K is None:
            return cv2.warpPerspective(src, self._H, (w, h), flags=interp,
                                       borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0))
        if self._maps is None:
            # 輸出像素 p → 原始鏡頭像素 = distort(K⁻¹ H⁻¹ p)；initUndistortRectifyMap 用
            # (newK·R)⁻¹ 把輸出像素轉到正規化座標，所以 newK = H·K、R = I 就是我們要的合成映射。
            self._maps = cv2.initUndistortRectifyMap(self._K, self._dist, np.eye(3), self._H @ self._K,
                                                     (w, h), cv2.CV_16SC2)
        return cv2.remap(src, self._maps[0], self._maps[1], interp,
                         borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0))

    def set_photometric_reference(self, screen_img: np.ndarray | None) -> None:
        """用一張螢幕影像（例如乾淨的 Remote Play 畫面或某張校正後畫面）的百分位數當參考；None = 用固定目標。"""
        if screen_img is None:
            self._photo_ref = None
        else:
            p_lo, p_hi = self.config.photo_percentiles
            self._photo_ref = _channel_percentiles(np.asarray(screen_img)[::4, ::4], p_lo, p_hi)
        self._photo_gain = self._photo_offset = None

    def _apply_photometric(self, img: np.ndarray) -> np.ndarray:
        cfg = self.config
        lo, hi = _channel_percentiles(img[::4, ::4], *cfg.photo_percentiles)
        if self._photo_ref is not None:
            t_lo, t_hi = self._photo_ref
        else:
            t_lo, t_hi = np.full(3, cfg.photo_target[0]), np.full(3, cfg.photo_target[1])
        gain = np.clip((t_hi - t_lo) / np.maximum(hi - lo, 1.0), *cfg.photo_gain_range)
        offset = t_lo - gain * lo
        if self._photo_gain is None or self._photo_offset is None:
            self._photo_gain, self._photo_offset = gain, offset
        else:
            a = float(cfg.photo_alpha)
            self._photo_gain = (1 - a) * self._photo_gain + a * gain
            self._photo_offset = (1 - a) * self._photo_offset + a * offset
        lut = np.clip(np.arange(256.0)[:, None] * self._photo_gain + self._photo_offset, 0, 255)
        return cv2.LUT(img, np.round(lut).astype(np.uint8).reshape(256, 1, 3))

    # ---- 除錯疊圖 ----

    def draw(self, img: np.ndarray, result: RectifyResult | None = None, *, grid: bool = True) -> np.ndarray:
        """在原始鏡頭影像上畫：偵測到的標記、內角、鎖定參考位置、畫面四邊形與格線、狀態文字。"""
        state = result.state if result is not None else self._state
        moved = result.moved if result is not None else self._moved
        color = _state_color(state, moved)
        for m in self._ref.values():
            cv2.polylines(img, [_fx(m)], True, (150, 150, 150), 1, cv2.LINE_AA, shift=4)
        markers = result.markers if result is not None else {}
        for role, m in markers.items():
            cv2.polylines(img, [_fx(m)], True, (0, 230, 0), 2, cv2.LINE_AA, shift=4)
            cv2.circle(img, _pt16(m[INNER_CORNER[role]]), 4 << 4, (0, 255, 255), -1, cv2.LINE_AA, shift=4)
            x, y = m.min(axis=0)
            _put_label(img, f"{ROLE_NAMES[role]}#{self.config.marker_ids[role]}", (int(x), int(y) - 6), (0, 230, 0), 0.5)
        corners = result.corners_cam if result is not None else self._corners_raw
        if corners is not None and self._H is not None:
            if grid:
                self._draw_grid(img, color)
            cv2.polylines(img, [_fx(corners)], True, color, 2, cv2.LINE_AA, shift=4)
            for c in corners:
                cv2.circle(img, _pt16(c), 3 << 4, color, -1, cv2.LINE_AA, shift=4)
        text = state.upper() + (" MOVED" if moved else "")
        if state == ACQUIRING:
            prog = result.lock_progress if result is not None else self.lock_progress
            text += f" {prog * 100:.0f}%"
        err = result.reproj_err_px if result is not None else self._reproj
        if err is not None:
            text += f"  err {err:.2f}px"
        if self.mode == "manual":
            text += "  [manual]"
        _put_label(img, text, (10, 26), color, 0.7)
        return img

    def _draw_grid(self, img: np.ndarray, color: tuple[int, int, int]) -> None:
        w, h = self.config.out_size
        t = np.linspace(0.0, 1.0, 33)
        lines = []
        for k in (0.25, 0.5, 0.75):
            lines.append(np.column_stack([np.full_like(t, k * w - 0.5), t * h - 0.5]))
            lines.append(np.column_stack([t * w - 0.5, np.full_like(t, k * h - 0.5)]))
        dim = tuple(int(c * 0.6) for c in color)
        for ln in lines:
            cv2.polylines(img, [_fx(self.screen_to_camera(ln))], False, dim, 1, cv2.LINE_AA, shift=4)

    # ---- 存檔 ----

    def to_dict(self) -> dict[str, Any]:
        def pts(a: np.ndarray | None) -> list[list[float]] | None:
            return None if a is None else np.asarray(a, np.float64).reshape(-1, 2).tolist()

        return {
            "kind": "opgta6.screen_calibration",
            "version": 1,
            "created": datetime.now().isoformat(timespec="seconds"),
            "mode": self.mode,
            "locked": self._state == LOCKED,
            "camera_size": list(self._cam_size) if self._cam_size else None,
            "out_size": list(self.config.out_size),
            "corners_cam": pts(self._corners_raw),
            "corners_undistorted": pts(self._corners_u),
            "homography": None if self._H is None else self._H.tolist(),
            "reference_markers": {ROLE_NAMES[r]: pts(m) for r, m in sorted(self._ref.items())},
            "marker_rotation": {ROLE_NAMES[r]: int(s) for r, s in sorted(self._orient_shift.items()) if s},
            "photo_reference": None if self._photo_ref is None else {
                "lo": self._photo_ref[0].tolist(), "hi": self._photo_ref[1].tolist()},
            "config": self.config.to_dict(),
            "intrinsics": None if self.intrinsics is None else self.intrinsics.to_dict(),
        }

    def save(self, path: str | Path) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(self.to_dict(), indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    @classmethod
    def load(
        cls, path: str | Path, *, intrinsics: LensIntrinsics | None = None, **overrides: Any
    ) -> ScreenRectifier:
        """讀校正 JSON（含設定）。overrides 覆寫設定欄位，例如 blur_sigma=0。"""
        d = json.loads(Path(path).read_text(encoding="utf-8"))
        cfg = RectifierConfig.from_dict(d.get("config") or {})
        if overrides:
            cfg = replace(cfg, **overrides)
        if intrinsics is None and d.get("intrinsics"):
            intrinsics = LensIntrinsics.from_dict(d["intrinsics"])
        r = cls(cfg, intrinsics)
        r.load_calibration(d)
        return r

    def load_calibration(self, src: str | Path | dict[str, Any]) -> None:
        """只載入幾何校正（四角、參考標記、標記方向、個別偏移、亮度參考），沿用目前的其他設定。"""
        d = src if isinstance(src, dict) else json.loads(Path(src).read_text(encoding="utf-8"))
        if d.get("kind") not in (None, "opgta6.screen_calibration"):
            raise ValueError(f"不是螢幕校正檔：kind={d.get('kind')!r}")
        offs = ((d.get("config") or {}).get("marker_offsets_mm")) or {}
        if offs:
            self.config.marker_offsets_mm = {str(k): (float(v[0]), float(v[1])) for k, v in offs.items()}
        self.reset()
        self._cam_size = None
        if d.get("camera_size"):
            self._ensure_camera_size(tuple(d["camera_size"]))
        self._orient_shift = {ROLE_NAMES.index(k): int(v) for k, v in (d.get("marker_rotation") or {}).items()}
        pr = d.get("photo_reference")
        self._photo_ref = None if not pr else (np.asarray(pr["lo"], np.float64), np.asarray(pr["hi"], np.float64))
        self.mode = d.get("mode") or "markers"
        corners_u = d.get("corners_undistorted") or d.get("corners_cam")
        if corners_u is None:
            return
        corners_u = np.asarray(corners_u, np.float64).reshape(4, 2)
        if d.get("corners_undistorted") is None and self._K is not None:
            corners_u = self._undistort(corners_u)
        ref = {ROLE_NAMES.index(k): np.asarray(v, np.float64).reshape(4, 2)
               for k, v in (d.get("reference_markers") or {}).items() if v is not None}
        if d.get("locked", True):
            self._lock(corners_u, ref)
            self._force_detect = bool(ref)  # 第一張就驗證（鏡頭可能在存檔後被動過）
        else:
            self._set_corners(corners_u)


# ---------------------------------------------------------------------------
# 包成 FrameSource
# ---------------------------------------------------------------------------


class RectifiedSource:
    """把鏡頭來源包成「已校正的螢幕畫面」來源（實作 FrameSource），感知模組可以直接吃。

    還沒有單應性的影格會被略過（read() 回傳 None，就像逾時）；最近的原始影格與 RectifyResult
    放在 last_raw / last_result，給 UI 畫鏡頭畫面用。
    """

    def __init__(self, source: FrameSource, rectifier: ScreenRectifier | None = None) -> None:
        self.source = source
        self.rectifier = rectifier or ScreenRectifier()
        self.name = f"{getattr(source, 'name', 'camera')}-rectified"
        self.last_raw: Frame | None = None
        self.last_result: RectifyResult | None = None

    def start(self) -> None:
        self.source.start()

    def read(self, timeout_s: float = 0.1) -> Frame | None:
        deadline = time.monotonic() + max(0.0, timeout_s)
        while True:
            f = self.source.read(max(0.0, deadline - time.monotonic()))
            if f is None:
                return None
            res = self.rectifier.process(f)
            self.last_raw, self.last_result = f, res
            if res.frame is not None:
                return res.frame
            if time.monotonic() >= deadline:
                return None

    def stop(self) -> None:
        self.source.stop()


# ---------------------------------------------------------------------------
# 繪圖小工具
# ---------------------------------------------------------------------------


def _fx(pts: np.ndarray) -> np.ndarray:
    """浮點座標 → cv2 繪圖用的 4 位元定點（shift=4）。"""
    return np.round(np.asarray(pts, np.float64).reshape(-1, 2) * 16).astype(np.int32)


def _pt16(p: np.ndarray) -> tuple[int, int]:
    q = _fx(p)[0]
    return int(q[0]), int(q[1])


def _state_color(state: str, moved: bool) -> tuple[int, int, int]:
    if moved:
        return (0, 0, 255)
    return {LOCKED: (0, 220, 0), ACQUIRING: (0, 200, 255)}.get(state, (160, 160, 160))


def _put_label(img: np.ndarray, text: str, org: tuple[int, int], color: tuple[int, int, int], scale: float) -> None:
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 4, cv2.LINE_AA)
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv2.LINE_AA)
