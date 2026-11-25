"""小地圖 GPS 路線 → 航向誤差、前方轉彎、自車座標的路線折線（仿 ETS2LA NavigationDetection）。

流程：裁出小地圖 ROI → HSV 色彩門檻 → 形態學（開、閉）→ 取最靠近玩家箭頭的連通元件
（相距很近、被圖示截斷的元件一起併入）→ 細線化（Zhang-Suen）後從箭頭沿骨架追出路線
（沒有 cv2.ximgproc 時改用逐列掃描）→ 平滑、依弧長重取樣成公尺折線 → 算各項輸出。

所有幾何設定都用正規化座標，可用 tools/minimap_tune.py 對著實際畫面調整後存到 configs/。
預設值對應模擬器 HUD（docs/ARCHITECTURE.md）；GTA6 實際數值要等解鎖後重新量測。

輸出慣例：自車座標 x 向前、y 向左（公尺）；角度與曲率左轉為正。
"""

from __future__ import annotations

import json
import math
import sys
import time
import tomllib
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = ROOT / "configs" / "minimap.json"

# OpenCV HSV：H 0..179、S 0..255、V 0..255。每列 [h_lo, s_lo, v_lo, h_hi, s_hi, v_hi]；h_lo > h_hi 代表色相跨 0 環繞。
COLOR_PRESETS: dict[str, list[list[int]]] = {
    # 模擬器／GTA6（據報為粉紅）：RGB(255, 64, 200) → H≈159、S≈191、V=255
    "gta6_pink": [[146, 70, 110, 174, 255, 255]],
    # GTA V 玩家自訂航點路線（紫色，約 RGB(164, 76, 242)）→ H≈136
    "gtav_purple": [[122, 70, 100, 148, 255, 255]],
    # GTA V 任務路線（黃色，約 RGB(240, 200, 80)）→ H≈22
    "gtav_yellow": [[13, 90, 120, 34, 255, 255]],
}


# ====================================================================== 設定
@dataclass
class MinimapConfig:
    # --- 幾何 ---
    roi: tuple[float, float, float, float] = (0.015, 0.73, 0.175, 0.97)  # 小地圖矩形（正規化 x0, y0, x1, y1）
    arrow_xy: tuple[float, float] = (0.5, 0.62)  # 玩家箭頭在 ROI 內的正規化位置
    heading_up: bool = True  # True：小地圖隨車頭旋轉（上 = 前）；False：北朝上，需偵測箭頭方向
    corner_radius_frac: float = 0.06  # ROI 圓角半徑 / ROI 短邊（圓角外的像素忽略；模擬器 0.014·H ≈ 0.058）
    # --- 顏色 ---
    color_preset: str = "gta6_pink"
    hsv_ranges: list[list[int]] = field(default_factory=list)  # 空 = 用 color_preset
    # --- 尺度 ---
    m_per_px: float = 1.5  # 在 ref_height 高的畫面上，小地圖 1 像素代表幾公尺
    ref_height: int = 720
    route_width_frac: float = 0.012  # 路線線寬 / 畫面高度
    max_work_height: int = 200  # ROI 高於此值時先縮小再處理（固定運算量）
    # --- 前瞻與轉彎 ---
    near_m: float = 25.0
    far_m: float = 80.0
    tangent_window_m: float = 10.0  # 切線／曲率估計用的弧長半窗
    turn_angle_deg: float = 35.0  # 路線方向偏離起始方向超過此角度 → 前方轉彎
    turn_search_m: float = 150.0
    curv_preview_m: float = 60.0  # curvature_ahead 取這段距離內的最大曲率
    curv_window_m: float = 20.0  # 曲率估計的弧長窗（窗內切線方向變化 / 窗長）
    turn_max_radius_m: float = 40.0  # 只有半徑小於此值的大角度轉向才算「前方轉彎」（緩彎交給 curvature_ahead）
    turn_persist_m: float = 20.0  # 轉向要在命中後這段距離仍維持（排除局部抖動）
    resample_m: float = 2.0
    # --- 透視（GTA6 開車時小地圖是往前傾的 3D 視角：遠處被壓縮，平行線往上收斂）---
    # persp_horizon_y：消失線在 ROI 內的正規化 y（通常為負 = 在 ROI 上方）；None = 平面俯視（GTA V、模擬器）
    # 量法：路線（固定寬度）的線寬 w(v) ∝ (v − 消失線)，量兩個高度的線寬就能解出來
    # persp_ratio：箭頭那一列「前後方向 m/px ÷ 左右方向 m/px」；m_per_px 是箭頭那一列的左右方向
    persp_horizon_y: float | None = None
    persp_ratio: float = 1.0
    # --- 判斷門檻 ---
    min_route_len_m: float = 15.0
    max_start_gap_m: float = 25.0  # 路線起點離箭頭的最大距離（箭頭會蓋住路線）
    min_width_ratio: float = 0.35  # 量到的線寬 / 預期線寬
    max_width_ratio: float = 2.6
    open_frac: float = 0.15  # 開運算核 / 線寬
    close_frac: float = 0.5  # 閉運算核 / 線寬
    # 與主元件相距小於幾倍線寬的元件一起併入（圖示、高架橋把線截斷）。1.5 → 2.2（2026-11-21）：州際公路的橋面
    # 把導航線蓋斷 12–14 px；825 張存檔畫面讀到路線的從 250 張變 258 張，其他畫面的路線幾乎不變
    merge_gap_frac: float = 2.2
    arrow_fill_frac: float = 0.02  # 箭頭半徑 / 畫面高度：此範圍內的路線像素取凸包填滿（補上箭頭蓋住的缺口）
    method: str = "thin"  # thin（細線化，預設）| rows（逐列掃描，僅適用車頭朝上）
    # --- 箭頭（北朝上時必要；車頭朝上時可當 HUD 是否存在的檢查）---
    arrow_check: bool = False
    arrow_hsv: list[int] = field(default_factory=lambda: [0, 0, 175, 179, 70, 255])  # 白色箭頭
    arrow_radius_frac: float = 0.07  # 箭頭搜尋半徑 / ROI 高
    arrow_min_frac: float = 0.06  # 搜尋圓內箭頭色像素比例下限

    def __post_init__(self) -> None:
        self.roi = tuple(float(v) for v in self.roi)  # type: ignore[assignment]
        self.arrow_xy = tuple(float(v) for v in self.arrow_xy)  # type: ignore[assignment]
        if not self.hsv_ranges:
            self.apply_preset(self.color_preset)
        self.hsv_ranges = [[int(v) for v in r] for r in self.hsv_ranges]

    def apply_preset(self, name: str) -> None:
        if name not in COLOR_PRESETS:
            raise KeyError(f"未知顏色預設 {name!r}；可用：{', '.join(COLOR_PRESETS)}")
        self.color_preset = name
        self.hsv_ranges = [list(r) for r in COLOR_PRESETS[name]]

    # ------------------------------------------------------------ 存取
    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        for k, v in d.items():
            if isinstance(v, tuple):
                d[k] = list(v)
        return d

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "MinimapConfig":
        names = {f.name for f in fields(cls)}
        unknown = sorted(set(d) - names)
        if unknown:
            print(f"[minimap] 設定檔有未知欄位，忽略：{unknown}", file=sys.stderr)
        return cls(**{k: v for k, v in d.items() if k in names})

    @classmethod
    def load(cls, path: str | Path | None = None) -> "MinimapConfig":
        """讀 .json 或 .toml（TOML 可放在 [minimap] 表內）。"""
        p = Path(path) if path else DEFAULT_CONFIG_PATH
        if p.suffix.lower() == ".toml":
            with open(p, "rb") as f:
                d = tomllib.load(f)
            d = d.get("minimap", d)
        else:
            d = json.loads(p.read_text())
        return cls.from_dict(d)

    def save(self, path: str | Path | None = None) -> Path:
        p = Path(path) if path else DEFAULT_CONFIG_PATH
        p.parent.mkdir(parents=True, exist_ok=True)
        d = self.to_dict()
        if p.suffix.lower() == ".toml":
            p.write_text("# 小地圖路線設定（tools/minimap_tune.py 產生）\n[minimap]\n" + _toml_body(d))
        else:
            p.write_text(json.dumps(d, ensure_ascii=False, indent=2) + "\n")
        return p


def _toml_value(v: Any) -> str:
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, (int, float)):
        return repr(float(v)) if isinstance(v, float) else str(v)
    if isinstance(v, str):
        return json.dumps(v, ensure_ascii=False)
    if isinstance(v, (list, tuple)):
        return "[" + ", ".join(_toml_value(x) for x in v) + "]"
    raise TypeError(f"TOML 不支援的型別 {type(v)}")


def _toml_body(d: dict[str, Any]) -> str:
    # None（例如沒有透視設定）在 TOML 裡無法表示 → 省略，讀回來時用預設值
    return "".join(f"{k} = {_toml_value(v)}\n" for k, v in d.items() if v is not None)


# ====================================================================== 結果
@dataclass
class MinimapResult:
    found: bool
    reason: str = ""  # 找不到時的原因
    heading_err_rad: float | None = None  # 近前瞻點（near_m）方位角，左正
    heading_err_far_rad: float | None = None  # 遠前瞻點（far_m）方位角
    route_dir_rad: float | None = None  # 近前瞻處路線切線方向（相對車頭）
    curvature: float | None = None  # 近前瞻處路線曲率 1/m（左正）
    curvature_ahead: float | None = None  # curv_preview_m 內絕對值最大的曲率（左正）
    turn_ahead: int = 0  # +1 左轉、-1 右轉、0 無
    turn_angle_rad: float | None = None
    turn_distance_m: float | None = None
    turn_radius_m: float | None = None
    route_xy: np.ndarray | None = None  # (N, 2) 公尺，自車座標，從路線起點開始
    route_len_m: float = 0.0
    start_gap_m: float | None = None
    approach_xy: tuple[float, float] | None = None  # 路線離箭頭太遠（找不到）時，最近路線點的自車座標（公尺）
    confidence: float = 0.0
    mask: np.ndarray | None = None  # 選中的路線元件（ROI 大小，uint8 0/255）
    color_mask: np.ndarray | None = None  # 所有符合顏色的像素（形態學後）
    roi_px: tuple[int, int, int, int] = (0, 0, 0, 0)
    arrow_px: tuple[float, float] = (0.0, 0.0)  # 箭頭在原始影格的像素位置
    arrow_dir: tuple[float, float] = (0.0, -1.0)  # 箭頭（車頭）方向在影像中的單位向量
    route_px: np.ndarray | None = None  # (N, 2) 路線在原始影格的像素座標（疊圖用）
    m_per_px: float = 0.0  # 原始影格上每像素公尺數
    ms: float = 0.0

    @property
    def heading_err_near_rad(self) -> float | None:
        return self.heading_err_rad

    @property
    def path_xy(self) -> np.ndarray | None:
        return self.route_xy

    def point_at(self, s_m: float) -> tuple[float, float] | None:
        if self.route_xy is None or len(self.route_xy) < 2:
            return None
        p = _point_at(self.route_xy, _arclen(self.route_xy), s_m)
        return float(p[0]), float(p[1])

    def plan_fields(self) -> dict[str, Any]:
        """對應 opgta6.types.Plan 的欄位（轉彎資訊放 debug）。"""
        if not self.found:
            return {}
        return {
            "heading_err_rad": self.heading_err_rad,
            "path_xy": self.route_xy,
            "debug": {
                "mm_turn_ahead": self.turn_ahead,
                "mm_turn_distance_m": self.turn_distance_m,
                "mm_curvature_ahead": self.curvature_ahead,
            },
        }


# ====================================================================== 幾何小工具
def _arclen(p: np.ndarray) -> np.ndarray:
    d = np.hypot(np.diff(p[:, 0]), np.diff(p[:, 1]))
    return np.concatenate([[0.0], np.cumsum(d)])


def _point_at(p: np.ndarray, s: np.ndarray, q: float) -> np.ndarray:
    q = min(max(q, 0.0), float(s[-1]))
    return np.array([np.interp(q, s, p[:, 0]), np.interp(q, s, p[:, 1])])


def _resample(p: np.ndarray, step: float) -> np.ndarray:
    s = _arclen(p)
    if s[-1] < 1e-6:
        return p[:1].copy()
    n = max(2, int(math.floor(s[-1] / step)) + 1)
    q = np.linspace(0.0, s[-1], n)
    return np.stack([np.interp(q, s, p[:, 0]), np.interp(q, s, p[:, 1])], axis=1)


def _smooth(p: np.ndarray, k: int) -> np.ndarray:
    """移動平均（端點用較短的窗，保留起訖點位置）。"""
    n = len(p)
    if k <= 1 or n < 3:
        return p
    k = min(k, n if n % 2 else n - 1)
    h = k // 2
    c = np.cumsum(np.vstack([np.zeros((1, 2)), p]), axis=0)
    i = np.arange(n)
    a, b = np.maximum(0, i - h), np.minimum(n, i + h + 1)
    return (c[b] - c[a]) / (b - a)[:, None]


def _refine_centerline(path: np.ndarray, mask: np.ndarray, half_w: float) -> np.ndarray:
    """把骨架點沿法線移到遮罩剖面的質心（次像素中心線；也消除細線化的鋸齒）。"""
    if len(path) < 3:
        return path
    t = np.gradient(path, axis=0)
    t = _smooth(t, 5)
    t /= np.maximum(np.linalg.norm(t, axis=1, keepdims=True), 1e-6)
    nrm = np.stack([-t[:, 1], t[:, 0]], axis=1)
    k = max(5, int(2 * half_w) | 1)
    o = np.linspace(-half_w, half_w, k)
    pts = path[:, None, :] + o[None, :, None] * nrm[:, None, :]
    mf = (mask > 0).astype(np.float32)
    v = cv2.remap(mf, pts[..., 0].astype(np.float32), pts[..., 1].astype(np.float32), cv2.INTER_LINEAR,
                  borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    sv = v.sum(axis=1)
    c = (v * o[None, :]).sum(axis=1) / np.maximum(sv, 1e-6)
    ok = sv > 0.25 * k
    c = np.where(ok, np.clip(c, -0.5 * half_w, 0.5 * half_w), 0.0)
    return path + c[:, None] * nrm


_OFFS = ((-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1))


def _trace_skeleton(sk: np.ndarray, hint: tuple[float, float], fwd: tuple[float, float], min_branch_px: float) -> np.ndarray | None:
    """在骨架上從最靠近箭頭（偏好前方）的像素出發，沿最「向前」的分支走到最遠端。回傳 (M, 2) 像素 (u, v)。"""
    ys, xs = np.nonzero(sk)
    n = len(ys)
    if n < 2:
        return None
    h, w = sk.shape
    idx = np.full((h + 2, w + 2), -1, np.int32)  # 外框一圈 -1，省去邊界判斷
    idx[ys + 1, xs + 1] = np.arange(n, dtype=np.int32)
    nb = np.stack([idx[ys + 1 + dy, xs + 1 + dx] for dy, dx in _OFFS], axis=1)
    du, dv = xs - hint[0], ys - hint[1]
    behind = -(du * fwd[0] + dv * fwd[1])
    score = np.hypot(du, dv) + 2.0 * np.maximum(behind, 0.0)
    s = int(np.argmin(score))
    nbl = nb.tolist()
    depth = [-1] * n
    parent = [-1] * n
    branch = [-1] * n
    depth[s] = 0
    queue = [s]
    head = 0
    while head < len(queue):
        i = queue[head]
        head += 1
        di, bi = depth[i] + 1, branch[i]
        for j in nbl[i]:
            if j >= 0 and depth[j] < 0:
                depth[j] = di
                parent[j] = i
                branch[j] = j if i == s else bi
                queue.append(j)
    # 各分支的最遠點與起始方向
    best = None
    best_score = -1e9
    far: dict[int, int] = {}
    for i in queue[1:]:
        b = branch[i]
        if b not in far or depth[i] > depth[far[b]]:
            far[b] = i
    if not far:
        return np.array([[xs[s], ys[s]]], np.float64)
    for f in far.values():
        # 起始方向：沿分支前進約 6 像素處
        k = f
        while depth[k] > 6:
            k = parent[k]
        vx, vy = xs[k] - xs[s], ys[k] - ys[s]
        nrm = math.hypot(vx, vy) or 1.0
        cosang = (vx * fwd[0] + vy * fwd[1]) / nrm
        sc = cosang + (0.0 if depth[f] >= min_branch_px else -3.0) + 1e-3 * depth[f]
        if sc > best_score:
            best_score, best = sc, f
    path = []
    k = best
    while k >= 0:
        path.append(k)
        k = parent[k]
    path.reverse()
    return np.stack([xs[path], ys[path]], axis=1).astype(np.float64)


def _trace_rows(mask: np.ndarray, hint: tuple[float, float], max_jump: float) -> np.ndarray | None:
    """逐列掃描（車頭朝上）：從箭頭那一列往上，每列取最接近上一個中心的連續段的中點。"""
    u_prev = hint[0]
    pts = []
    v0 = int(round(hint[1]))
    for v in range(min(v0, mask.shape[0] - 1), -1, -1):
        cols = np.flatnonzero(mask[v])
        if len(cols) == 0:
            if pts:
                break
            continue
        splits = np.flatnonzero(np.diff(cols) > 1) + 1
        runs = np.split(cols, splits)
        centers = np.array([(r[0] + r[-1]) / 2.0 for r in runs])
        j = int(np.argmin(np.abs(centers - u_prev)))
        if abs(centers[j] - u_prev) > max_jump and pts:
            break
        u_prev = centers[j]
        pts.append((u_prev, float(v)))
    return np.array(pts, np.float64) if len(pts) >= 2 else None


# ====================================================================== 主類別
class MinimapRoute:
    """從小地圖讀出 GPS 路線。process(bgr) → MinimapResult；draw(img, result) 疊圖。"""

    def __init__(self, cfg: MinimapConfig | None = None) -> None:
        self.cfg = cfg or MinimapConfig()
        self._geom_key: tuple | None = None
        self._prev_heading: float | None = None
        self.has_thinning = hasattr(cv2, "ximgproc") and hasattr(cv2.ximgproc, "thinning")

    def set_config(self, cfg: MinimapConfig) -> None:
        self.cfg = cfg
        self._geom_key = None

    # ------------------------------------------------------------ 幾何快取
    def _geometry(self, w: int, h: int) -> None:
        c = self.cfg
        key = (
            w, h, c.roi, c.arrow_xy, c.corner_radius_frac, c.max_work_height, c.route_width_frac,
            c.open_frac, c.close_frac, c.merge_gap_frac, c.arrow_fill_frac, c.arrow_radius_frac,
        )
        if key == self._geom_key:
            return
        x0 = int(round(min(c.roi[0], c.roi[2]) * w))
        x1 = int(round(max(c.roi[0], c.roi[2]) * w))
        y0 = int(round(min(c.roi[1], c.roi[3]) * h))
        y1 = int(round(max(c.roi[1], c.roi[3]) * h))
        x0, y0 = max(0, min(w - 2, x0)), max(0, min(h - 2, y0))
        x1, y1 = max(x0 + 2, min(w, x1)), max(y0 + 2, min(h, y1))
        self.roi_px = (x0, y0, x1, y1)
        rw, rh = x1 - x0, y1 - y0
        self.scale = min(1.0, c.max_work_height / rh)  # 工作解析度 / 原始
        self.work_wh = (max(2, int(round(rw * self.scale))), max(2, int(round(rh * self.scale))))
        ww, wh = self.work_wh
        self.arrow_w = (c.arrow_xy[0] * ww, c.arrow_xy[1] * wh)  # 工作座標中的箭頭位置
        # 原始影格每像素公尺數 → 工作座標每像素公尺數
        self.mpp_frame = c.m_per_px * c.ref_height / h
        self.mpp = self.mpp_frame / self.scale
        self.width_px = max(1.0, c.route_width_frac * h * self.scale)  # 工作座標中的預期線寬
        # 核一定要奇數：OpenCV 偶數核的錨點不在中心，開／閉運算會把遮罩平移一個像素
        k_open = int(round(c.open_frac * self.width_px)) | 1
        k_close = int(round(c.close_frac * self.width_px)) | 1
        self.k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_open, k_open)) if k_open >= 3 else None
        self.k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_close, k_close)) if k_close >= 3 else None
        g = max(3, int(round(c.merge_gap_frac * self.width_px)) | 1)
        self.k_merge = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (g, g))
        self.arrow_fill_px = int(round(c.arrow_fill_frac * h * self.scale))
        # 圓角遮罩
        cm = np.full((wh, ww), 255, np.uint8)
        r = int(round(c.corner_radius_frac * min(ww, wh)))
        if r >= 2:
            cm[:] = 0
            cv2.rectangle(cm, (r, 0), (ww - 1 - r, wh - 1), 255, -1)
            cv2.rectangle(cm, (0, r), (ww - 1, wh - 1 - r), 255, -1)
            for cx, cy in ((r, r), (ww - 1 - r, r), (r, wh - 1 - r), (ww - 1 - r, wh - 1 - r)):
                cv2.circle(cm, (cx, cy), r, 255, -1)
        self.corner_mask = cm
        # 到小地圖外框（含圓角）的距離：路線在外框被截斷處，細線化的分叉要裁掉
        padded = cv2.copyMakeBorder(cm, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)
        self.border_dt = cv2.distanceTransform(padded, cv2.DIST_L2, 3)[1:-1, 1:-1]
        ar = max(2, int(round(c.arrow_radius_frac * wh)))
        am = np.zeros((wh, ww), np.uint8)
        cv2.circle(am, (int(round(self.arrow_w[0])), int(round(self.arrow_w[1]))), ar, 255, -1)
        self.arrow_disc = am
        self.arrow_disc_n = max(1, int(np.count_nonzero(am)))
        self._geom_key = key

    @staticmethod
    def _fill_holes(mask: np.ndarray, max_area: float) -> np.ndarray:
        """補上被前景完全包圍、面積小於 max_area 的背景洞。"""
        inv = (mask == 0).astype(np.uint8)
        n, lab, st, _ = cv2.connectedComponentsWithStats(inv, connectivity=4)
        if n <= 2:
            return mask
        h, w = mask.shape
        out = mask
        for i in range(1, n):
            x, y, bw, bh, area = st[i]
            if area > max_area or x == 0 or y == 0 or x + bw >= w or y + bh >= h:
                continue
            if out is mask:
                out = mask.copy()
            out[lab == i] = 255
        return out

    # ------------------------------------------------------------ 顏色
    @staticmethod
    def hsv_mask(hsv: np.ndarray, ranges: list[list[int]]) -> np.ndarray:
        """多組 HSV 範圍的聯集（h_lo > h_hi 時跨 0 環繞）。"""
        out = None
        for r in ranges:
            hl, sl, vl, hh, sh, vh = (int(v) for v in r)
            if hl <= hh:
                m = cv2.inRange(hsv, (hl, sl, vl), (hh, sh, vh))
            else:
                m = cv2.inRange(hsv, (hl, sl, vl), (179, sh, vh)) | cv2.inRange(hsv, (0, sl, vl), (hh, sh, vh))
            out = m if out is None else (out | m)
        return out if out is not None else np.zeros(hsv.shape[:2], np.uint8)

    def _arrow_dir(self, hsv: np.ndarray) -> tuple[tuple[float, float] | None, float]:
        """箭頭方向（影像中單位向量）與搜尋圓內箭頭色比例。用三角形「最尖的頂點」決定方向。"""
        m = self.hsv_mask(hsv, [self.cfg.arrow_hsv]) & self.arrow_disc
        frac = float(np.count_nonzero(m)) / self.arrow_disc_n
        if frac < self.cfg.arrow_min_frac:
            return None, frac
        cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        if not cnts:
            return None, frac
        cnt = max(cnts, key=cv2.contourArea)
        if cv2.contourArea(cnt) < 4:
            return None, frac
        mo = cv2.moments(cnt)
        cx, cy = mo["m10"] / mo["m00"], mo["m01"] / mo["m00"]
        tri = cv2.minEnclosingTriangle(cnt.astype(np.float32))[1]
        if tri is None:
            return None, frac
        tri = tri.reshape(-1, 2)
        # 最尖的頂點 = 離另外兩點中點最遠者
        best, best_d = None, -1.0
        for i in range(3):
            a, b, c = tri[i], tri[(i + 1) % 3], tri[(i + 2) % 3]
            d = float(np.linalg.norm(a - (b + c) / 2))
            if d > best_d:
                best, best_d = a, d
        vx, vy = best[0] - cx, best[1] - cy
        n = math.hypot(vx, vy)
        if n < 1e-6:
            return None, frac
        return (vx / n, vy / n), frac

    # ------------------------------------------------------------ 主流程
    def px_to_ego(self, path_px: np.ndarray, fwd: tuple[float, float] = (0.0, -1.0)) -> np.ndarray:
        """工作座標像素 → 自車座標（x 前、y 左，公尺）。有透視設定時（車頭朝上）用地面單應性換算：
        左右 m/px 與「到消失線的距離」成反比；前後距離 = r·mpp·da·(da/d − 1)（da、d 為箭頭列、該列到消失線的距離）。"""
        c = self.cfg
        du = path_px[:, 0] - self.arrow_w[0]
        dv = path_px[:, 1] - self.arrow_w[1]
        if c.persp_horizon_y is not None and c.heading_up:
            vh = c.persp_horizon_y * self.work_wh[1]
            da = self.arrow_w[1] - vh
            if da > 1.0:
                d = np.maximum(path_px[:, 1] - vh, 0.08 * da)  # 太靠近消失線時夾住（遠處誤差爆炸）
                k = da / d
                return np.stack([c.persp_ratio * self.mpp * da * (k - 1.0), -du * self.mpp * k], axis=1)
        fx, fy = fwd
        return np.stack([(du * fx + dv * fy) * self.mpp, (du * fy - dv * fx) * self.mpp], axis=1)

    def process(self, bgr: np.ndarray) -> MinimapResult:
        t0 = time.perf_counter()
        c = self.cfg
        h, w = bgr.shape[:2]
        self._geometry(w, h)
        x0, y0, x1, y1 = self.roi_px
        res = MinimapResult(found=False, roi_px=self.roi_px, m_per_px=self.mpp_frame)
        res.arrow_px = (x0 + self.arrow_w[0] / self.scale, y0 + self.arrow_w[1] / self.scale)
        roi = bgr[y0:y1, x0:x1]
        if self.scale < 1.0:
            # 縮小比例不大（1080p 約 0.77）：線性內插比 INTER_AREA 快很多，粗線不受影響
            roi = cv2.resize(roi, self.work_wh, interpolation=cv2.INTER_LINEAR if self.scale > 0.5 else cv2.INTER_AREA)
        hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)

        def done(reason: str) -> MinimapResult:
            res.reason = reason
            res.ms = (time.perf_counter() - t0) * 1e3
            self._prev_heading = None
            return res

        fwd: tuple[float, float] = (0.0, -1.0)
        if not c.heading_up or c.arrow_check:
            d, frac = self._arrow_dir(hsv)
            if d is None:
                return done(f"arrow_not_found({frac:.2f})")
            if not c.heading_up:
                fwd = d
        res.arrow_dir = fwd

        mask = self.hsv_mask(hsv, c.hsv_ranges)
        mask &= self.corner_mask
        if self.k_open is not None:
            mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, self.k_open)
        if self.k_close is not None:
            mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, self.k_close)
        res.color_mask = mask
        n_lab, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
        min_area = 0.5 * self.width_px * self.width_px
        cand = [i for i in range(1, n_lab) if stats[i, cv2.CC_STAT_AREA] >= min_area]
        if not cand:
            return done("no_route_pixels")
        # 每個元件離箭頭的最近距離
        ys, xs = np.nonzero(labels)
        lab = labels[ys, xs]
        dist = np.hypot(xs - self.arrow_w[0], ys - self.arrow_w[1])
        dmin = np.full(n_lab, np.inf)
        np.minimum.at(dmin, lab, dist)
        best = min(cand, key=lambda i: dmin[i])
        start_gap_m = float(dmin[best]) * self.mpp
        res.start_gap_m = start_gap_m
        if start_gap_m > c.max_start_gap_m:
            # 最近的路線點（例如停在停車場、路線在旁邊的馬路上）→ 回報方向，讓上層朝它開過去
            k = int(np.argmin(np.where(lab == best, dist, np.inf)))
            q = self.px_to_ego(np.array([[float(xs[k]), float(ys[k])]]), fwd)[0]
            res.approach_xy = (float(q[0]), float(q[1]))
            return done(f"route_far_from_arrow({start_gap_m:.0f}m)")
        # 由近到遠試最多 3 個元件：離箭頭最近的那塊可能只是被高架橋截斷的一小段（不像線），
        # 真正的路線在幾公尺外（2026-11-21 第四十八輪：州際公路兩個車道的橋面把線蓋斷兩次）
        fail = None
        got = None
        for best in sorted(cand, key=lambda i: dmin[i])[:3]:
            if float(dmin[best]) * self.mpp > c.max_start_gap_m:
                break
            got = self._trace_component(labels, best, cand, fwd)
            if isinstance(got, str):
                fail = fail or got
                got = None
                continue
            res.start_gap_m = float(dmin[best]) * self.mpp
            break
        if got is None:
            return done(fail or "trace_failed")
        route_mask, trace_mask, area, path_px, width_ratio = got
        res.mask = route_mask
        # 粗線的兩端（線頭、ROI 邊緣截斷處）細線化後會分叉成短枝 → 兩端各去掉約半個線寬；
        # 末端貼著小地圖外框時（路線出框）再往回裁到離外框 0.9 個線寬以上
        trim = int(round(0.5 * self.width_px))
        if len(path_px) > 4 * trim + 2:
            path_px = path_px[trim : len(path_px) - trim]
        bd = self.border_dt[
            np.clip(np.round(path_px[:, 1]).astype(int), 0, self.work_wh[1] - 1),
            np.clip(np.round(path_px[:, 0]).astype(int), 0, self.work_wh[0] - 1),
        ]
        k = len(path_px)
        while k > 2 and bd[k - 1] < 0.9 * self.width_px:
            k -= 1
        path_px = path_px[:k]
        # 次像素中心線：沿法線取遮罩剖面的質心
        path_px = _refine_centerline(path_px, trace_mask, 0.8 * self.width_px)
        path_px = _smooth(path_px, 5)

        # 像素 → 自車座標（公尺）：前 = 箭頭方向，左 = 箭頭方向逆時針轉 90°（螢幕上看）
        xy = self.px_to_ego(path_px, fwd)
        xy = np.vstack([[0.0, 0.0], xy])  # 路線從自車出發（被箭頭蓋住、被裁掉的一小段以直線補上）
        path_px = np.vstack([[self.arrow_w[0], self.arrow_w[1]], path_px])
        route = _resample(xy, c.resample_m)
        s = _arclen(route)
        L = float(s[-1])
        if L < c.min_route_len_m:
            # 只看得到一小段（例如路線從車後開始、繞一圈才上大路）：回報這段的終點方向，讓上層朝它轉過去
            if L > 1.0:
                res.approach_xy = (float(route[-1, 0]), float(route[-1, 1]))
            return done(f"route_too_short({L:.0f}m)")
        res.route_xy = route
        res.route_len_m = L
        # 疊圖用的影格像素座標
        rp = _resample(path_px, max(1.0, c.resample_m / self.mpp))
        res.route_px = np.stack([x0 + rp[:, 0] / self.scale, y0 + rp[:, 1] / self.scale], axis=1)

        # 前瞻方位角
        pn = _point_at(route, s, c.near_m)
        res.heading_err_rad = float(math.atan2(pn[1], pn[0]))
        if L >= 0.5 * c.far_m:
            pf = _point_at(route, s, c.far_m)
            res.heading_err_far_rad = float(math.atan2(pf[1], pf[0]))
        # 近處切線與曲率
        wnd = max(c.tangent_window_m, 2.0 * self.mpp)
        sa, sb = max(0.0, c.near_m - wnd), min(L, c.near_m + wnd)
        a, b = _point_at(route, s, sa), _point_at(route, s, sb)
        res.route_dir_rad = float(math.atan2(b[1] - a[1], b[0] - a[0]))
        # 曲率與轉彎只看實際追到的路線：自車到路線起點的補線（路線畫在車道中心、自車在旁邊車道時會有一段斜線）不算
        # 箭頭補洞範圍內的路線形狀是補出來的，也不算
        s_skip = max(float(np.hypot(xy[1, 0], xy[1, 1])), (self.arrow_fill_px + 0.5 * self.width_px) * self.mpp)
        i_first = int(np.searchsorted(s, s_skip + 0.5 * c.resample_m))
        if len(route) - i_first >= 4:
            self._turns(res, route[i_first:], s[i_first:], wnd)
        res.confidence = self._confidence(res, width_ratio, area, mask)
        res.found = True
        res.ms = (time.perf_counter() - t0) * 1e3
        return res

    def _trace_component(self, labels: np.ndarray, best: int, cand: list[int], fwd) -> str | tuple:
        """從元件 best 出發（併入鄰近元件、補缺口）追出路線中心線；失敗 → 原因字串，
        成功 →（路線遮罩, 追蹤遮罩, 面積, 中心線像素, 線寬比）。"""
        c = self.cfg
        sel = labels == best
        # 被圖示截斷的鄰近元件一起併入（最多兩輪）
        cand_set = set(cand) - {best}
        for _ in range(2):
            if not cand_set:
                break
            near = cv2.dilate(sel.astype(np.uint8), self.k_merge) > 0
            touch = set(np.unique(labels[near & (labels > 0)]).tolist()) & cand_set
            if not touch:
                break
            sel |= np.isin(labels, list(touch))
            cand_set -= touch
        route_mask = sel.astype(np.uint8) * 255
        if len(set(np.unique(labels[sel]).tolist())) > 1 and self.k_merge is not None:
            # 併入了好幾段：段與段之間的缺口補起來（高架橋、天橋畫在導航線上面，把線蓋斷成幾段；
            # 不補的話骨架只追得到離箭頭最近的那一小段 → 判成「不像線」。2026-11-21 第四十七輪：
            # 卡車在州際公路橋下，路線清清楚楚卻 60 s 讀不到）
            route_mask = cv2.morphologyEx(route_mask, cv2.MORPH_CLOSE, self.k_merge)
        # 路線上的小圖示會在線帶中間挖洞（骨架會從旁邊的細縫繞過去）→ 把被路線包圍的小洞補起來
        route_mask = self._fill_holes(route_mask, max_area=4.0 * self.width_px * self.width_px)

        # 箭頭畫在路線上面，兩側殘留的細條會讓骨架分叉 → 把箭頭附近的路線像素取凸包填滿（補上箭頭的缺口）
        trace_mask = route_mask
        if self.arrow_fill_px >= 1:
            ax, ay = self.arrow_w
            r = self.arrow_fill_px
            yy, xx = np.nonzero(route_mask[max(0, int(ay - r)) : int(ay + r) + 1, max(0, int(ax - r)) : int(ax + r) + 1])
            if len(yy) >= 3:
                xx = xx + max(0, int(ax - r))
                yy = yy + max(0, int(ay - r))
                inside = np.hypot(xx - ax, yy - ay) <= r
                if np.count_nonzero(inside) >= 3:
                    hull = cv2.convexHull(np.stack([xx[inside], yy[inside]], axis=1).astype(np.int32))
                    trace_mask = route_mask.copy()
                    cv2.fillConvexPoly(trace_mask, hull, 255)
        area = float(np.count_nonzero(trace_mask))

        # 骨架與路線追蹤
        hint = self.arrow_w
        if c.method == "thin" and self.has_thinning:
            # 只在路線的外接矩形內細線化（省時間；細線化的成本與面積成正比）
            bx, by, bw, bh = cv2.boundingRect(trace_mask)
            x0b, y0b = max(0, bx - 1), max(0, by - 1)
            x1b, y1b = min(trace_mask.shape[1], bx + bw + 1), min(trace_mask.shape[0], by + bh + 1)
            sk_sub = cv2.ximgproc.thinning(trace_mask[y0b:y1b, x0b:x1b])
            sk_len = float(np.count_nonzero(sk_sub))
            path_px = _trace_skeleton(sk_sub, (hint[0] - x0b, hint[1] - y0b), fwd, min_branch_px=2.0 * self.width_px)
            if path_px is not None:
                path_px = path_px + np.array([x0b, y0b], np.float64)
        else:
            sk_len = 0.0
            path_px = _trace_rows(trace_mask, hint, max_jump=1.5 * self.width_px) if c.heading_up else None
        if path_px is None or len(path_px) < 2:
            return "trace_failed"
        if sk_len <= 0:
            sk_len = float(_arclen(path_px)[-1])
        width_ratio = area / max(sk_len, 1.0) / self.width_px
        if not (c.min_width_ratio <= width_ratio <= c.max_width_ratio):
            return f"not_line_like(w×{width_ratio:.2f})"
        return route_mask, trace_mask, area, path_px, width_ratio

    def _turns(self, res: MinimapResult, route: np.ndarray, s: np.ndarray, wnd: float) -> None:
        """沿路線的切線方向；曲率用固定弧長窗內的方向變化（比逐點微分穩定，720p 每像素 1.5 m 時尤其重要）。
        偏離起始方向超過門檻、持續、且等效半徑夠小 → 前方轉彎（路口式）。"""
        c = self.cfg
        n = len(route)
        k = max(1, int(round(0.5 * wnd / c.resample_m)))
        if n < 2 * k + 2:
            return
        ar = np.arange(n)
        d = route[np.clip(ar + k, 0, n - 1)] - route[np.clip(ar - k, 0, n - 1)]
        th = np.unwrap(np.arctan2(d[:, 1], d[:, 0]))
        m = max(1, int(round(0.5 * c.curv_window_m / c.resample_m)))
        i0, i1 = np.clip(ar - m, 0, n - 1), np.clip(ar + m, 0, n - 1)
        kap = (th[i1] - th[i0]) / np.maximum(s[i1] - s[i0], 1e-6)
        res.curvature = float(np.interp(c.near_m, s, kap))
        prev = s <= c.curv_preview_m
        if np.any(prev):
            j = int(np.argmax(np.abs(kap[prev])))
            res.curvature_ahead = float(kap[prev][j])
        ref_end = max(1, int(np.searchsorted(s, min(8.0, 0.25 * s[-1]))))
        th_ref = float(np.mean(th[: ref_end + 1]))
        dth = th - th_ref
        thr = math.radians(c.turn_angle_deg)
        search = s <= c.turn_search_m
        hit = np.flatnonzero(search & (np.abs(dth) > thr))
        if len(hit) == 0:
            return
        i_hit = int(hit[0])
        sign = 1.0 if dth[i_hit] > 0 else -1.0
        # 轉彎總角度：命中點之後 35 m 內同方向的最大偏轉
        after = (s >= s[i_hit]) & (s <= s[i_hit] + 35.0)
        total = float(np.max(sign * dth[after])) * sign
        # 持續性：命中點之後 turn_persist_m 處的方向仍要偏在同一側（排除繞過圖示的局部抖動）
        s_chk = min(float(s[i_hit]) + c.turn_persist_m, float(s[-1]))
        if s_chk - float(s[i_hit]) >= 0.5 * c.turn_persist_m:
            d_chk = float(np.interp(s_chk, s, dth))
            if sign * d_chk < 0.6 * thr:
                return
        # 轉彎位置：偏轉達到總角度一半之處；等效半徑：偏轉 10% → 90% 之間的弧長 / 0.8·總角度
        sd = sign * dth
        a_tot = abs(total)
        j = i_hit
        while j > 0 and sd[j] > 0.5 * a_tot:
            j -= 1
        ja = j
        while ja > 0 and sd[ja] > 0.1 * a_tot:
            ja -= 1
        jb = j
        while jb < n - 1 and sd[jb] < 0.9 * a_tot:
            jb += 1
        radius = float(max(s[jb] - s[ja], 1e-3) / (0.8 * a_tot))
        res.turn_angle_rad = total
        res.turn_radius_m = radius
        if radius <= c.turn_max_radius_m:
            res.turn_ahead = int(sign)
            res.turn_distance_m = float(s[j])

    def _confidence(self, res: MinimapResult, width_ratio: float, area: float, color_mask: np.ndarray) -> float:
        c = self.cfg
        c_len = min(1.0, res.route_len_m / 60.0) ** 0.5
        c_gap = max(0.0, 1.0 - (res.start_gap_m or 0.0) / c.max_start_gap_m) ** 0.5
        c_w = max(0.0, 1.0 - abs(math.log(max(width_ratio, 1e-3))) / math.log(c.max_width_ratio))
        total = float(np.count_nonzero(color_mask))
        c_clutter = min(1.0, area / total) if total > 0 else 0.0
        c_tmp = 1.0
        if self._prev_heading is not None and res.heading_err_rad is not None:
            c_tmp = math.exp(-abs(res.heading_err_rad - self._prev_heading) / 0.35)
        self._prev_heading = res.heading_err_rad
        conf = c_len * c_gap * (0.4 + 0.6 * c_w) * (0.6 + 0.4 * c_clutter) * (0.7 + 0.3 * c_tmp)
        return float(min(1.0, max(0.0, conf)))

    # ------------------------------------------------------------ 疊圖
    def draw(self, img: np.ndarray, res: MinimapResult) -> np.ndarray:
        x0, y0, x1, y1 = res.roi_px
        if x1 <= x0:
            return img
        col = (0, 255, 0) if res.found else (0, 0, 255)
        cv2.rectangle(img, (x0, y0), (x1 - 1, y1 - 1), col, 1)
        ax, ay = res.arrow_px
        cv2.circle(img, (int(round(ax)), int(round(ay))), 3, (255, 255, 255), -1)
        if res.found and res.route_px is not None:
            pts = np.round(res.route_px).astype(np.int32).reshape(-1, 1, 2)
            cv2.polylines(img, [pts], False, (0, 255, 0), 1, cv2.LINE_AA)
            for sm, cc in ((self.cfg.near_m, (0, 255, 255)), (self.cfg.far_m, (255, 128, 0))):
                p = self._route_px_at(res, sm)
                if p is not None:
                    cv2.circle(img, p, 3, cc, -1)
            if res.turn_ahead and res.turn_distance_m is not None:
                p = self._route_px_at(res, res.turn_distance_m)
                if p is not None:
                    cv2.drawMarker(img, p, (0, 0, 255), cv2.MARKER_TILTED_CROSS, 8, 2)
        txt = self.summary(res)
        cv2.putText(img, txt, (x0, max(14, y0 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(img, txt, (x0, max(14, y0 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.42, col, 1, cv2.LINE_AA)
        return img

    @staticmethod
    def summary(res: MinimapResult) -> str:
        if not res.found:
            return f"MM -- {res.reason}"
        hn = math.degrees(res.heading_err_rad or 0.0)
        t = f"MM h{hn:+.0f}"
        if res.heading_err_far_rad is not None:
            t += f"/{math.degrees(res.heading_err_far_rad):+.0f}"
        if res.turn_ahead:
            t += f" {'L' if res.turn_ahead > 0 else 'R'}{abs(math.degrees(res.turn_angle_rad or 0)):.0f}@{res.turn_distance_m:.0f}m"
        return t + f" c{res.confidence:.2f}"

    def _route_px_at(self, res: MinimapResult, s_m: float) -> tuple[int, int] | None:
        if res.route_px is None or res.route_xy is None or len(res.route_px) < 2:
            return None
        frac = min(1.0, max(0.0, s_m / max(res.route_len_m, 1e-6)))
        sp = _arclen(res.route_px)
        p = _point_at(res.route_px, sp, frac * sp[-1])
        return int(round(p[0])), int(round(p[1]))


# ====================================================================== 合成畫面（測試與調校工具的示範用）
def render_demo_frame(
    route_xy: np.ndarray | None,
    width: int = 1280,
    height: int = 720,
    cfg: MinimapConfig | None = None,
    heading_map_rad: float = 0.0,
    route_bgr: tuple[int, int, int] = (200, 64, 255),
    route_alpha: float = 1.0,
    draw_hud: bool = True,
    draw_arrow: bool = True,
    seed: int = 0,
) -> np.ndarray:
    """畫一張模擬器風格的畫面：背景雜訊＋左下圓角小地圖（深色底、灰色道路）＋粉紅路線＋白色箭頭。

    route_xy：自車座標（公尺）的路線折線；heading_map_rad：北朝上小地圖中車頭的方位（逆時針為正）。
    heading_up 的設定時 heading_map_rad 應為 0。
    """
    cfg = cfg or MinimapConfig()
    rng = np.random.default_rng(seed)
    img = rng.integers(40, 140, (height // 8 + 1, width // 8 + 1, 3), dtype=np.uint8)
    img = cv2.resize(img, (width, height), interpolation=cv2.INTER_LINEAR)
    if not draw_hud:
        return img
    x0 = int(round(cfg.roi[0] * width))
    y0 = int(round(cfg.roi[1] * height))
    x1 = int(round(cfg.roi[2] * width))
    y1 = int(round(cfg.roi[3] * height))
    rw, rh = x1 - x0, y1 - y0
    layer = np.full((rh, rw, 3), (58, 52, 46), np.uint8)
    # 灰色道路格網（隨地圖方位旋轉）
    mpp = cfg.m_per_px * cfg.ref_height / height
    ax, ay = cfg.arrow_xy[0] * rw, cfg.arrow_xy[1] * rh
    f = np.array([-math.sin(heading_map_rad), -math.cos(heading_map_rad)])
    left = np.array([f[1], -f[0]])
    road_w = max(1, int(round(0.006 * height)))
    for k in range(-6, 7):
        for a, b in (((k * 60.0, -400.0), (k * 60.0, 400.0)), ((-400.0, k * 60.0), (400.0, k * 60.0))):
            p = np.array([ax, ay]) + (a[0] * f + a[1] * left) / mpp
            q = np.array([ax, ay]) + (b[0] * f + b[1] * left) / mpp
            cv2.line(layer, tuple(np.round(p).astype(int)), tuple(np.round(q).astype(int)), (105, 105, 105), road_w, cv2.LINE_AA)
    if route_xy is not None and len(route_xy) >= 2:
        r = np.asarray(route_xy, np.float64)
        pts = np.array([ax, ay]) + (r[:, :1] * f + r[:, 1:2] * left) / mpp
        lw = max(1, int(round(cfg.route_width_frac * height)))
        rl = layer.copy()
        cv2.polylines(rl, [np.round(pts * 16).astype(np.int32).reshape(-1, 1, 2)], False, route_bgr, lw, cv2.LINE_AA, shift=4)
        layer = cv2.addWeighted(rl, route_alpha, layer, 1.0 - route_alpha, 0.0)
    if draw_arrow:
        s = 0.018 * height
        tip = np.array([ax, ay]) + f * s
        bl = np.array([ax, ay]) - f * s * 0.7 + left * s * 0.75
        br = np.array([ax, ay]) - f * s * 0.7 - left * s * 0.75
        tri = np.round(np.array([tip, bl, br]) * 16).astype(np.int32).reshape(-1, 1, 2)
        cv2.fillPoly(layer, [tri], (245, 245, 245), cv2.LINE_AA, shift=4)
    # 圓角合成
    m = np.zeros((rh, rw), np.uint8)
    rr = int(round(cfg.corner_radius_frac * min(rw, rh)))
    cv2.rectangle(m, (rr, 0), (rw - 1 - rr, rh - 1), 255, -1)
    cv2.rectangle(m, (0, rr), (rw - 1, rh - 1 - rr), 255, -1)
    for cx, cy in ((rr, rr), (rw - 1 - rr, rr), (rr, rh - 1 - rr), (rw - 1 - rr, rh - 1 - rr)):
        cv2.circle(m, (cx, cy), rr, 255, -1)
    sub = img[y0:y1, x0:x1]
    sub[m > 0] = layer[m > 0]
    return img


def demo_route(kind: str = "right_turn") -> np.ndarray:
    """示範路線（自車座標，公尺）：straight / left_curve / right_turn / left_turn。"""
    if kind == "straight":
        x = np.linspace(0.0, 200.0, 101)
        return np.stack([x, np.zeros_like(x)], axis=1)
    if kind == "left_curve":
        R = 120.0
        t = np.linspace(0.0, 1.6, 120)
        return np.stack([R * np.sin(t), R * (1 - np.cos(t))], axis=1)
    sgn = -1.0 if kind == "right_turn" else 1.0
    R, d0 = 12.0, 60.0
    a = np.linspace(0.0, math.pi / 2, 30)
    straight = np.stack([np.linspace(0.0, d0, 31), np.zeros(31)], axis=1)
    arc = np.stack([d0 + R * np.sin(a), sgn * R * (1 - np.cos(a))], axis=1)
    out = np.stack([np.full(41, d0 + R), sgn * (R + np.linspace(0.0, 120.0, 41))], axis=1)
    return np.concatenate([straight, arc[1:], out[1:]])
