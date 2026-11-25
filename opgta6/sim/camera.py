"""針孔相機：追尾鏡頭／引擎蓋鏡頭的內外參、投影、近平面裁切與地面單應性矩陣。

世界座標：x 東、y 北、z 上（公尺）；相機座標：X 右、Y 下、Z 前（OpenCV 慣例）。
預設值依 docs/ARCHITECTURE.md「模擬器 HUD 與鏡頭預設」。
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class CameraSpec:
    """相機擺位。forward：相機相對車身中心的前後位置（+ 前），追尾鏡頭為負值。"""

    mode: str
    hfov_deg: float
    height: float
    pitch_deg: float  # 俯角（向下為正）
    forward: float
    yaw_tau_s: float  # 偏航跟隨延遲（GTA 追尾鏡頭的「慢半拍」；0 = 剛性固定）

    @staticmethod
    def chase() -> "CameraSpec":
        """追尾鏡頭：車後 6.0 m、離地 2.2 m、俯角 8°、HFOV 70°，偏航有一點延遲。"""
        return CameraSpec("chase", 70.0, 2.2, 8.0, -6.0, 0.25)

    @staticmethod
    def hood(car_length: float = 4.6) -> "CameraSpec":
        """引擎蓋鏡頭：車頭位置、離地 1.2 m、俯角 0°、HFOV 60°，與車身剛性固定。"""
        return CameraSpec("hood", 60.0, 1.2, 0.0, 0.5 * car_length, 0.0)

    @staticmethod
    def by_name(name: str, car_length: float = 4.6) -> "CameraSpec":
        """chase | hood，可加覆寫：chase:h=3.1,back=9.6,pitch=9.3,hfov=70,tau=0.25（GTA6 追尾鏡頭幾何）。"""
        import dataclasses

        base, _, opts = name.partition(":")
        if base == "chase":
            spec = CameraSpec.chase()
        elif base == "hood":
            spec = CameraSpec.hood(car_length)
        else:
            raise ValueError(f"未知鏡頭模式：{name}（chase|hood[:h=,back=,pitch=,hfov=,tau=]）")
        keys = {"h": "height", "back": "forward", "pitch": "pitch_deg", "hfov": "hfov_deg", "tau": "yaw_tau_s"}
        kw = {}
        for item in filter(None, opts.split(",")):
            k, _, v = item.partition("=")
            if k.strip() not in keys:
                raise ValueError(f"鏡頭參數 {k} 不認得（可用 {', '.join(keys)}）")
            val = float(v)
            kw[keys[k.strip()]] = -val if k.strip() == "back" else val
        return dataclasses.replace(spec, **kw) if kw else spec


class Camera:
    """內參固定、外參每張影格更新的針孔相機。"""

    def __init__(self, spec: CameraSpec, width: int, height: int) -> None:
        self.spec = spec
        self.width, self.height = width, height
        self.f = (width / 2.0) / math.tan(math.radians(spec.hfov_deg) / 2.0)
        self.cx, self.cy = width / 2.0, height / 2.0
        self.h = spec.height
        th = math.radians(spec.pitch_deg)
        self.sin_t, self.cos_t = math.sin(th), math.cos(th)
        self.set_pose(0.0, 0.0, 0.0)

    # ---------------- 內參 ----------------
    @property
    def K(self) -> np.ndarray:
        return np.array([[self.f, 0, self.cx], [0, self.f, self.cy], [0, 0, 1.0]])

    @property
    def horizon_v(self) -> float:
        """地平線所在的影像列（無滾轉 → 水平線）。"""
        return self.cy - self.f * self.sin_t / self.cos_t

    def row_ground_distance(self, v: np.ndarray | float) -> np.ndarray:
        """影像列 v 對應的地面「前方距離」（相機偏航方向；地平線以上為 inf）。"""
        v = np.asarray(v, dtype=np.float64)
        ang = np.arctan((v - self.cy) / self.f) + math.atan2(self.sin_t, self.cos_t)  # 低於水平的角度
        with np.errstate(divide="ignore"):
            return np.where(ang > 1e-6, self.h / np.tan(np.maximum(ang, 1e-6)), np.inf)

    def row_for_distance(self, dist: float) -> float:
        """地面前方距離 dist 對應的影像列。"""
        ang = math.atan2(self.h, dist) - math.atan2(self.sin_t, self.cos_t)
        return self.cy + self.f * math.tan(ang)

    # ---------------- 外參 ----------------
    def set_pose(self, x: float, y: float, yaw: float) -> None:
        """相機位置（地面投影 x, y；高度固定 spec.height）與偏航。"""
        self.px, self.py, self.yaw = x, y, yaw
        self.cos_y, self.sin_y = math.cos(yaw), math.sin(yaw)

    def to_cam(self, x, y, z=0.0):
        """世界點（陣列或純量）→ 相機座標 (X, Y, Z)。"""
        dx = x - self.px
        dy = y - self.py
        dz = z - self.h
        a = dx * self.cos_y + dy * self.sin_y  # 前方
        b = -dx * self.sin_y + dy * self.cos_y  # 左方
        return -b, -a * self.sin_t - dz * self.cos_t, a * self.cos_t - dz * self.sin_t

    def dir_to_cam(self, dx, dy, dz=0.0):
        """世界方向向量（不含平移）→ 相機座標。"""
        a = dx * self.cos_y + dy * self.sin_y
        b = -dx * self.sin_y + dy * self.cos_y
        return -b, -a * self.sin_t - dz * self.cos_t, a * self.cos_t - dz * self.sin_t

    def forward_dist(self, x, y):
        """世界點在相機偏航方向上的前方距離（地面）。"""
        return (x - self.px) * self.cos_y + (y - self.py) * self.sin_y

    def project(self, X, Y, Z):
        """相機座標 → 像素（呼叫者需保證 Z > 0）。"""
        return self.cx + self.f * X / Z, self.cy + self.f * Y / Z

    def project_world(self, x, y, z=0.0):
        X, Y, Z = self.to_cam(x, y, z)
        u, v = self.project(X, Y, Z)
        return u, v, Z

    def ground_homography(self) -> np.ndarray:
        """3×3 G：齊次地面座標 (x, y, 1) → 齊次像素。影像→地面用 inv(G)。"""
        c, s = self.cos_y, self.sin_y
        # a = c·x + s·y + a0；X = s·x − c·y + x0
        a_row = np.array([c, s, -(c * self.px + s * self.py)])
        x_row = np.array([s, -c, -s * self.px + c * self.py])
        y_row = -self.sin_t * a_row + np.array([0.0, 0.0, self.h * self.cos_t])
        z_row = self.cos_t * a_row + np.array([0.0, 0.0, self.h * self.sin_t])
        A = np.stack([x_row, y_row, z_row])
        return self.K @ A

    def describe(self) -> dict:
        return {
            "mode": self.spec.mode,
            "width": self.width,
            "height": self.height,
            "fx": self.f,
            "fy": self.f,
            "cx": self.cx,
            "cy": self.cy,
            "hfov_deg": self.spec.hfov_deg,
            "cam_height_m": self.spec.height,
            "pitch_down_deg": self.spec.pitch_deg,
            "forward_of_car_center_m": self.spec.forward,
            "horizon_v": self.horizon_v,
        }


def clip_polygon(P: np.ndarray, coef: tuple[float, float, float, float]) -> np.ndarray | None:
    """Sutherland–Hodgman：以單一平面 a·X + b·Y + c·Z + d ≥ 0 裁切多邊形。

    P 形狀 (3, N)（相機座標）。全在內側回傳原陣列；全在外側回傳 None。
    非凸多邊形裁切後可能出現沿裁切線的退化邊，偶奇填色下不影響結果。
    """
    a, b, c, d = coef
    g = a * P[0] + b * P[1] + c * P[2] + d
    inside = g >= 0.0
    if inside.all():
        return P
    if not inside.any():
        return None
    gn = np.roll(g, -1)
    cross = inside != np.roll(inside, -1)
    denom = np.where(cross, g - gn, 1.0)
    t = np.where(cross, g / denom, 0.0)
    Pn = np.roll(P, -1, axis=1)
    I = P + t * (Pn - P)
    cand = np.stack([P, I], axis=2).reshape(3, -1)
    mask = np.stack([inside, cross], axis=1).reshape(-1)
    out = cand[:, mask]
    return out if out.shape[1] >= 3 else None


def clip_planes(near: float, guard_tan: float) -> list[tuple[float, float, float, float]]:
    """近平面 Z ≥ near，加上左右防護平面 |X| ≤ guard_tan·Z（避免像素座標過大）。"""
    return [(0.0, 0.0, 1.0, -near), (-1.0, 0.0, guard_tan, 0.0), (1.0, 0.0, guard_tan, 0.0)]


def clip_all(P: np.ndarray, planes) -> np.ndarray | None:
    for pl in planes:
        P = clip_polygon(P, pl)
        if P is None:
            return None
    return P
