"""共用的針孔相機模型：內參（由水平 FOV 與解析度推得）、外參（高度、俯角、位置），
以及影像 ↔ 地面（z = 0 平面）的雙向投影。

座標慣例（見 docs/ARCHITECTURE.md）：
- 自車座標：x 向前、y 向左、z 向上（公尺），原點在自車中心的地面投影。
- 相機座標（OpenCV 慣例）：X 向右、Y 向下、Z 沿光軸向前。
- 影像座標：u 向右、v 向下（像素）。

預設值對應模擬器的追尾鏡頭：車後 6.0 m、離地 2.2 m、俯角 8°、水平 FOV 70°。
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field, fields, replace
from typing import Any

import numpy as np


@dataclass(frozen=True)
class CameraModel:
    """針孔相機。所有衍生矩陣在建構時算好；要改參數請用 `replace()`。"""

    width: int = 1280
    height: int = 720
    hfov_deg: float = 70.0
    cam_height_m: float = 2.2  # 相機離地高度
    pitch_deg: float = 8.0  # 俯角，向下為正
    x_m: float = -6.0  # 相機在自車座標的位置（負 = 車後）
    y_m: float = 0.0
    yaw_deg: float = 0.0  # 相機相對車頭的偏航（左正）；追尾鏡頭隨轉向擺動時可即時更新
    cx: float | None = None  # 主點；None = 影像中心
    cy: float | None = None

    # 衍生量（不參與比較）
    fx: float = field(init=False, repr=False, compare=False)
    fy: float = field(init=False, repr=False, compare=False)
    K: np.ndarray = field(init=False, repr=False, compare=False)
    R: np.ndarray = field(init=False, repr=False, compare=False)  # 自車 → 相機 旋轉（列 = 相機軸在自車座標的方向）
    C: np.ndarray = field(init=False, repr=False, compare=False)  # 相機中心（自車座標）

    def __post_init__(self) -> None:
        fx = (self.width / 2.0) / math.tan(math.radians(self.hfov_deg) / 2.0)
        cx = self.width / 2.0 if self.cx is None else float(self.cx)
        cy = self.height / 2.0 if self.cy is None else float(self.cy)
        K = np.array([[fx, 0.0, cx], [0.0, fx, cy], [0.0, 0.0, 1.0]])
        th, ps = math.radians(self.pitch_deg), math.radians(self.yaw_deg)
        f = np.array([math.cos(th) * math.cos(ps), math.cos(th) * math.sin(ps), -math.sin(th)])
        r = np.array([math.sin(ps), -math.cos(ps), 0.0])
        d = np.cross(f, r)
        R = np.stack([r, d, f])
        C = np.array([self.x_m, self.y_m, self.cam_height_m])
        for k, v in (("fx", fx), ("fy", fx), ("K", K), ("R", R), ("C", C)):
            object.__setattr__(self, k, v)
        object.__setattr__(self, "_cx", cx)
        object.__setattr__(self, "_cy", cy)

    # ------------------------------------------------------------ 建構輔助
    @classmethod
    def sim_chase(cls, width: int = 1280, height: int = 720) -> "CameraModel":
        """模擬器追尾鏡頭（ARCHITECTURE.md）。"""
        return cls(width=width, height=height, hfov_deg=70.0, cam_height_m=2.2, pitch_deg=8.0, x_m=-6.0)

    @classmethod
    def sim_hood(cls, width: int = 1280, height: int = 720) -> "CameraModel":
        """模擬器引擎蓋鏡頭（選用）：離地 1.2 m、車頭位置、俯角 0°、水平 FOV 60°。
        這個視角看不到自車，請搭配 EgoCarBox(enabled=False)。"""
        return cls(width=width, height=height, hfov_deg=60.0, cam_height_m=1.2, pitch_deg=0.0, x_m=2.3)

    def replace(self, **kw: Any) -> "CameraModel":
        return replace(self, **kw)

    def scaled(self, width: int, height: int) -> "CameraModel":
        """同一支相機、縮放後的影像（FOV 不變，主點等比例縮放）。"""
        sx, sy = width / self.width, height / self.height
        cx = None if self.cx is None else self.cx * sx
        cy = None if self.cy is None else self.cy * sy
        return replace(self, width=int(width), height=int(height), cx=cx, cy=cy)

    def to_dict(self) -> dict[str, Any]:
        d = {f.name: getattr(self, f.name) for f in fields(self) if f.init}
        return {k: v for k, v in d.items() if v is not None}

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "CameraModel":
        names = {f.name for f in fields(cls) if f.init}
        return cls(**{k: v for k, v in d.items() if k in names})

    # ------------------------------------------------------------ 基本量
    @property
    def principal(self) -> tuple[float, float]:
        return self._cx, self._cy  # type: ignore[attr-defined]

    @property
    def vfov_deg(self) -> float:
        return math.degrees(2.0 * math.atan((self.height / 2.0) / self.fy))

    def horizon_v(self) -> float:
        """地平線所在的影像列（無側傾時為水平線）。"""
        return self.principal[1] - self.fy * math.tan(math.radians(self.pitch_deg))

    @staticmethod
    def pitch_from_horizon(v_horizon: float, height: int, hfov_deg: float, width: int) -> float:
        """校正用：由畫面上量到的地平線列反推俯角（度，向下為正）。"""
        fy = (width / 2.0) / math.tan(math.radians(hfov_deg) / 2.0)
        return math.degrees(math.atan((height / 2.0 - v_horizon) / fy))

    # ------------------------------------------------------------ 投影
    def ego_to_cam(self, pts: np.ndarray) -> np.ndarray:
        """(N, 3) 自車座標 → (N, 3) 相機座標。"""
        p = np.asarray(pts, dtype=np.float64).reshape(-1, 3)
        return (p - self.C) @ self.R.T

    def project(self, pts: np.ndarray, z_min: float = 0.05) -> tuple[np.ndarray, np.ndarray]:
        """(N, 3) 自車座標 → (N, 2) 像素 uv 與 valid（在相機前方）。"""
        pc = self.ego_to_cam(pts)
        z = pc[:, 2]
        valid = z > z_min
        zs = np.where(valid, z, 1.0)
        cx, cy = self.principal
        uv = np.stack([self.fx * pc[:, 0] / zs + cx, self.fy * pc[:, 1] / zs + cy], axis=1)
        return uv, valid

    def ground_to_image(self, xy: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """(N, 2) 地面點（自車座標，z = 0）→ (N, 2) 像素與 valid。"""
        p = np.asarray(xy, dtype=np.float64).reshape(-1, 2)
        return self.project(np.concatenate([p, np.zeros((len(p), 1))], axis=1))

    def pixel_rays(self, uv: np.ndarray) -> np.ndarray:
        """(N, 2) 像素 → (N, 3) 自車座標中的射線方向（未正規化）。"""
        q = np.asarray(uv, dtype=np.float64).reshape(-1, 2)
        cx, cy = self.principal
        rc = np.stack([(q[:, 0] - cx) / self.fx, (q[:, 1] - cy) / self.fy, np.ones(len(q))], axis=1)
        return rc @ self.R

    def image_to_ground(self, uv: np.ndarray, max_range_m: float = 500.0) -> tuple[np.ndarray, np.ndarray]:
        """(N, 2) 像素 → (N, 2) 地面點（自車座標）與 valid（射線朝下且在 max_range 內）。"""
        rays = self.pixel_rays(uv)
        rz = rays[:, 2]
        valid = rz < -1e-9
        t = np.where(valid, -self.C[2] / np.where(valid, rz, -1.0), 0.0)
        pts = self.C[None, :2] + t[:, None] * rays[:, :2]
        dist = np.hypot(pts[:, 0] - self.C[0], pts[:, 1] - self.C[1])
        valid &= dist < max_range_m
        return pts, valid

    def ground_maps(self, max_range_m: float = 1e4) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """每個像素對應的地面座標 (gx, gy)（float32，自車座標）與 valid（射線朝下）。合成畫面與 IPM 用。"""
        us, vs = np.meshgrid(np.arange(self.width, dtype=np.float64), np.arange(self.height, dtype=np.float64))
        g, ok = self.image_to_ground(np.stack([us.ravel(), vs.ravel()], axis=1), max_range_m=max_range_m)
        shp = (self.height, self.width)
        return g[:, 0].reshape(shp).astype(np.float32), g[:, 1].reshape(shp).astype(np.float32), ok.reshape(shp)

    # ------------------------------------------------------------ 單應性
    def H_ground_to_image(self) -> np.ndarray:
        """3×3 單應性：地面 (x, y, 1) → 影像齊次座標。"""
        t = -self.R @ self.C
        M = np.stack([self.R[:, 0], self.R[:, 1], t], axis=1)
        return self.K @ M

    def H_image_to_ground(self) -> np.ndarray:
        return np.linalg.inv(self.H_ground_to_image())

    def bev(self, x_range: tuple[float, float], y_range: tuple[float, float], res_x: float, res_y: float) -> "BEVGrid":
        """鳥瞰格網（逆透視映射）。x_range = (近, 遠)、y_range = (右, 左)，單位公尺。"""
        return BEVGrid(self, x_range, y_range, res_x, res_y)


@dataclass
class BEVGrid:
    """鳥瞰圖：列 0 = 最遠（x_max），往下 x 變小；行 0 = 最左（y_max），往右 y 變小。"""

    cam: CameraModel
    x_range: tuple[float, float]
    y_range: tuple[float, float]
    res_x: float
    res_y: float

    def __post_init__(self) -> None:
        self.x_min, self.x_max = float(self.x_range[0]), float(self.x_range[1])
        self.y_min, self.y_max = float(self.y_range[0]), float(self.y_range[1])
        self.rows = int(round((self.x_max - self.x_min) / self.res_x))
        self.cols = int(round((self.y_max - self.y_min) / self.res_y))
        # BEV 像素 (c, r, 1) → 地面 (x, y, 1)：以像素中心為準
        A = np.array(
            [
                [0.0, -self.res_x, self.x_max - 0.5 * self.res_x],
                [-self.res_y, 0.0, self.y_max - 0.5 * self.res_y],
                [0.0, 0.0, 1.0],
            ]
        )
        self.A = A
        self.H_bev_to_image = self.cam.H_ground_to_image() @ A

    @property
    def shape(self) -> tuple[int, int]:
        return self.rows, self.cols

    def warp(self, img: np.ndarray, interp: int | None = None, border_value: int = 0) -> np.ndarray:
        import cv2

        flags = (cv2.INTER_LINEAR if interp is None else interp) | cv2.WARP_INVERSE_MAP
        return cv2.warpPerspective(
            img, self.H_bev_to_image, (self.cols, self.rows), flags=flags,
            borderMode=cv2.BORDER_CONSTANT, borderValue=border_value,
        )

    def valid_mask(self, image_valid: np.ndarray | None = None) -> np.ndarray:
        """BEV 中「看得到地面」的像素：在地平線下、落在畫面內，且（可選）影像遮罩為真。"""
        import cv2

        h, w = self.cam.height, self.cam.width
        src = np.full((h, w), 255, np.uint8) if image_valid is None else (image_valid > 0).astype(np.uint8) * 255
        m = self.warp(src, interp=cv2.INTER_NEAREST, border_value=0)
        # 地平線以上（或太接近地平線）的格點沒有意義
        xs = self.x_of_row(np.arange(self.rows))
        ys = self.y_of_col(np.arange(self.cols))
        gx, gy = np.meshgrid(xs, ys, indexing="ij")
        _, ok = self.cam.ground_to_image(np.stack([gx.ravel(), gy.ravel()], axis=1))
        m[~ok.reshape(self.rows, self.cols)] = 0
        return m

    def x_of_row(self, r: np.ndarray | float) -> np.ndarray:
        return self.x_max - (np.asarray(r, dtype=np.float64) + 0.5) * self.res_x

    def y_of_col(self, c: np.ndarray | float) -> np.ndarray:
        return self.y_max - (np.asarray(c, dtype=np.float64) + 0.5) * self.res_y

    def row_of_x(self, x: np.ndarray | float) -> np.ndarray:
        return (self.x_max - np.asarray(x, dtype=np.float64)) / self.res_x - 0.5

    def col_of_y(self, y: np.ndarray | float) -> np.ndarray:
        return (self.y_max - np.asarray(y, dtype=np.float64)) / self.res_y - 0.5


# ---------------------------------------------------------------- 自車遮罩
@dataclass
class EgoCarBox:
    """自車外形：全長的車身（到引擎蓋高度）＋較短的車廂（到車頂高度）兩個長方體。

    追尾鏡頭裡自車擋住畫面下方中央；車頭比車頂低，用單一長方體會把前方 20–40 m 的路面也遮掉。
    """

    # 預設值對應模擬器的自車（opgta6/sim：長 4.6、寬 1.9、高 1.45 m）；GTA6 的車依實際畫面調整
    length_m: float = 4.6
    width_m: float = 1.9
    height_m: float = 1.45  # 車頂高度
    hood_height_m: float = 0.95  # 車身（引擎蓋、行李箱）高度
    cabin_rear_m: float = -1.45  # 車廂後緣（相對車身中心）
    cabin_front_m: float = 1.05  # 車廂前緣（擋風玻璃頂端）
    center_x_m: float = 0.0  # 車身中心在自車座標的 x
    margin_m: float = 0.15  # 每邊外擴
    enabled: bool = True  # 引擎蓋／第一人稱視角設 False（不遮自車）

    def to_dict(self) -> dict[str, float]:
        return asdict(self)


def project_box_polygon(
    cam: CameraModel,
    x0: float, x1: float, y0: float, y1: float, z0: float, z1: float,
    z_near: float = 0.1,
) -> np.ndarray | None:
    """把自車座標中的長方體投影成影像上的凸包（先以 Z = z_near 平面裁切）。"""
    import cv2

    corners = np.array([[x, y, z] for x in (x0, x1) for y in (y0, y1) for z in (z0, z1)], dtype=np.float64)
    pc = cam.ego_to_cam(corners)
    edges = [(i, j) for i in range(8) for j in range(i + 1, 8) if bin(i ^ j).count("1") == 1]
    pts = [pc[i] for i in range(8) if pc[i, 2] > z_near]
    for i, j in edges:
        zi, zj = pc[i, 2], pc[j, 2]
        if (zi > z_near) != (zj > z_near):
            t = (z_near - zi) / (zj - zi)
            pts.append(pc[i] + t * (pc[j] - pc[i]))
    if len(pts) < 3:
        return None
    p = np.array(pts)
    cx, cy = cam.principal
    uv = np.stack([cam.fx * p[:, 0] / p[:, 2] + cx, cam.fy * p[:, 1] / p[:, 2] + cy], axis=1)
    uv = np.clip(uv, -4.0 * cam.width, 5.0 * cam.width)
    hull = cv2.convexHull(uv.astype(np.float32))
    return hull.reshape(-1, 2)


def ego_car_polygons(cam: CameraModel, car: EgoCarBox | None = None) -> list[np.ndarray]:
    """自車在影像上的多邊形（車身、車廂各一個，像素 float32）；看不到的部分省略。"""
    car = car or EgoCarBox()
    if not car.enabled:
        return []
    hl, hw, m = car.length_m / 2.0, car.width_m / 2.0, car.margin_m
    cx = car.center_x_m
    out = []
    body = project_box_polygon(cam, cx - hl - m, cx + hl + m, -hw - m, hw + m, 0.0, car.hood_height_m + m)
    cabin = project_box_polygon(
        cam, cx + car.cabin_rear_m - m, cx + car.cabin_front_m + m, -hw - m, hw + m, 0.0, car.height_m + m
    )
    for poly in (body, cabin):
        if poly is not None:
            out.append(poly)
    return out


def ego_car_polygon(cam: CameraModel, car: EgoCarBox | None = None) -> np.ndarray | None:
    """自車輪廓的凸包（像素，float32）；看不到自車時回傳 None。遮罩請用 ego_car_polygons（較貼合）。"""
    import cv2

    polys = ego_car_polygons(cam, car)
    if not polys:
        return None
    return cv2.convexHull(np.concatenate(polys).astype(np.float32)).reshape(-1, 2)


def polygon_mask(height: int, width: int, polygons: list[np.ndarray], value: int = 255) -> np.ndarray:
    """多個多邊形（像素座標）→ uint8 遮罩。"""
    import cv2

    m = np.zeros((height, width), np.uint8)
    for poly in polygons:
        if poly is None or len(poly) < 3:
            continue
        cv2.fillPoly(m, [np.round(poly).astype(np.int32).reshape(-1, 1, 2)], value)
    return m


def rect_norm_to_px(rect: tuple[float, float, float, float], width: int, height: int) -> tuple[int, int, int, int]:
    """正規化矩形 (x0, y0, x1, y1) → 像素 (x0, y0, x1, y1)，已裁到畫面內且至少 1 像素。"""
    x0 = int(round(min(rect[0], rect[2]) * width))
    x1 = int(round(max(rect[0], rect[2]) * width))
    y0 = int(round(min(rect[1], rect[3]) * height))
    y1 = int(round(max(rect[1], rect[3]) * height))
    x0, x1 = max(0, min(width - 1, x0)), max(1, min(width, x1))
    y0, y1 = max(0, min(height - 1, y0)), max(1, min(height, y1))
    return x0, y0, max(x0 + 1, x1), max(y0 + 1, y1)


def exclusion_mask(
    cam: CameraModel,
    car: EgoCarBox | None = None,
    hud_rects_norm: list[tuple[float, float, float, float]] | None = None,
    extra_polys_norm: list[list[tuple[float, float]]] | None = None,
) -> np.ndarray:
    """有效像素遮罩（255 = 可用）：扣掉自車、HUD 矩形與自訂多邊形。"""
    h, w = cam.height, cam.width
    bad: list[np.ndarray] = []
    if car is not None:
        bad.extend(ego_car_polygons(cam, car))
    for r in hud_rects_norm or []:
        x0, y0, x1, y1 = rect_norm_to_px(r, w, h)
        bad.append(np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], np.float32))
    for p in extra_polys_norm or []:
        a = np.asarray(p, np.float32).reshape(-1, 2) * np.array([w, h], np.float32)
        bad.append(a)
    return 255 - polygon_mask(h, w, bad)
