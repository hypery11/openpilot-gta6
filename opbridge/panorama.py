"""追尾鏡頭 → 以車頭為準的寬視角全景（擋風玻璃位置、例如 120°）：鏡頭左右掃，邊掃邊把真的畫面補進畫布。

為什麼：很多自駕模型的前鏡頭是 120° 廣角；GTA6 的追尾鏡頭只有 70°，而且遊戲沒有 FOV、第一人稱設定
（2026-11-22 查過「控制模式」與「鏡頭」全部 24 項）。直接從一張追尾畫面重投影成 120°：地面有 94% 是真的
（鏡頭在車後上方，看得到兩側路面），地平線以上兩側只有 11% 是真的，其他都是邊緣拉長的假畫面。
鏡頭是繞著車子轉的（右搖桿 = 環視），小地圖箭頭給出「車頭相對鏡頭」的角度 → 每一張都知道是從哪個方向拍的，
可以投影回車頭座標的畫布上。

幾何（車身座標：x 前、y 左、z 上，原點 = 車身中心的地面）：
- 虛擬相機在 (vx, 0, vh)，水平視角 hfov，俯角 0。
- 追尾鏡頭繞車身中心轉：偏角 phi（鏡頭方向相對車頭，左正）時位置 = Rz(phi)·(cam_x, 0)、高 cam_h、俯角 cam_pitch。
  小地圖箭頭 arrow（車頭相對鏡頭，右正）＝ phi（度）。
- 地平線以下的像素：視線打到地面的點，投影到追尾鏡頭；以上：只看方向（遠景）。
- 落在追尾畫面裡、而且不在自己車身框（ego rect）裡的像素才算「真的」，寫進畫布；其他保留畫布上次的內容。
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


# GTA6 HUD 在 1920×1080 畫面上的位置（正規化）：左下小地圖＋導航提示、右上通緝星星與圖示
HUD_RECTS = ((0.0, 0.73, 0.19, 1.0), (0.90, 0.0, 1.0, 0.11))


@dataclass(frozen=True)
class PanoSpec:
    width: int = 640
    height: int = 360
    hfov_deg: float = 120.0
    vx: float = 1.0  # 虛擬相機在車身中心前方幾公尺（擋風玻璃）
    vh: float = 1.5
    cam_x: float = -9.6  # 追尾鏡頭（偏角 0 時）在車身中心後方
    cam_h: float = 3.1
    cam_pitch_deg: float = 6.5
    cam_hfov_deg: float = 70.0
    src_w: int = 1920
    src_h: int = 1080


class Panorama:
    def __init__(self, spec: PanoSpec | None = None, ego_rect: tuple[float, float, float, float] = (0.40, 0.52, 0.60, 0.84)):
        self.s = spec or PanoSpec()
        s = self.s
        self.f = 0.5 * s.width / math.tan(math.radians(s.hfov_deg / 2))
        self.fs = 0.5 * s.src_w / math.tan(math.radians(s.cam_hfov_deg / 2))
        u, v = np.meshgrid(np.arange(s.width) + 0.5, np.arange(s.height) + 0.5)
        # 視線（車身座標）：前 = 1、左 = −a、上 = −b
        a = (u - 0.5 * s.width) / self.f
        b = (v - 0.5 * s.height) / self.f
        self.dx, self.dy, self.dz = np.ones_like(a), -a, -b
        self.ground = self.dz < -1e-3
        with np.errstate(divide="ignore"):
            t = np.where(self.ground, -s.vh / self.dz, 0.0)
        self.gx = s.vx + t * self.dx  # 地面點
        self.gy = t * self.dy
        self.ego_rect = ego_rect
        self.canvas = np.zeros((s.height, s.width, 3), np.uint8)
        self.age = np.full((s.height, s.width), 1e9, np.float32)  # 每個像素上次更新後多久（s）
        self.t_last: float | None = None
        self._cache: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}

    def maps(self, phi_deg: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """鏡頭偏角 phi（度，左正）→ remap 用的 (map_x, map_y, valid)。每 0.5° 快取一次。"""
        key = int(round(phi_deg * 2))
        if key in self._cache:
            return self._cache[key]
        s = self.s
        phi = math.radians(key / 2.0)
        c, sn = math.cos(phi), math.sin(phi)
        # 追尾鏡頭位置（繞車身中心轉）
        px, py = c * s.cam_x, sn * s.cam_x
        # 世界 → 鏡頭水平座標（鏡頭前方 = 車頭方向轉 phi）
        def to_cam(x, y):
            return c * x + sn * y, -sn * x + c * y

        gxc, gyc = to_cam(self.gx - px, self.gy - py)
        gzc = -s.cam_h * np.ones_like(gxc)
        dxc, dyc = to_cam(self.dx, self.dy)
        X = np.where(self.ground, gxc, dxc)
        Y = np.where(self.ground, gyc, dyc)
        Z = np.where(self.ground, gzc, self.dz)
        # 俯角：鏡頭的前方往下轉 pitch
        p = math.radians(s.cam_pitch_deg)
        fwd = X * math.cos(p) - Z * math.sin(p)
        down = -(X * math.sin(p) + Z * math.cos(p))
        right = -Y
        with np.errstate(divide="ignore", invalid="ignore"):
            mu = self.fs * right / fwd + 0.5 * s.src_w
            mv = self.fs * down / fwd + 0.5 * s.src_h
        # 天空高過追尾畫面上緣：用畫面最上面一列（天空）往上延伸，不然全景上半部是一大塊黑（2026-11-22 實測：
        # 模型一直說「煞停避免碰撞」）
        sky_clamp = ~self.ground & (fwd > 0.1) & (mu >= 0) & (mu <= s.src_w - 1) & (mv < 0)
        mv = np.where(sky_clamp, 0.0, mv)
        ok = (fwd > 0.1) & (mu >= 0) & (mu <= s.src_w - 1) & (mv >= 0) & (mv <= s.src_h - 1)
        def in_rect(r):
            x0, y0, x1, y1 = r
            return (mu >= x0 * s.src_w) & (mu <= x1 * s.src_w) & (mv >= y0 * s.src_h) & (mv <= y1 * s.src_h)

        bad = in_rect(self.ego_rect)
        for r in HUD_RECTS:  # 小地圖、通緝星星、導航提示：不是場景
            bad |= in_rect(r)
        valid = ok & ~bad
        mx = np.where(valid, mu, -1).astype(np.float32)
        my = np.where(valid, mv, -1).astype(np.float32)
        out = (mx, my, valid)
        if len(self._cache) > 400:
            self._cache.clear()
        self._cache[key] = out
        return out

    def update(self, t: float, bgr: np.ndarray, phi_deg: float) -> np.ndarray:
        """一張追尾畫面（BGR、src_w×src_h）＋鏡頭偏角 → 更新畫布，回傳畫布（BGR）。"""
        import cv2

        mx, my, valid = self.maps(phi_deg)
        img = cv2.remap(bgr, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
        dt = 0.0 if self.t_last is None else max(0.0, t - self.t_last)
        self.t_last = t
        self.age += dt
        self.canvas[valid] = img[valid]
        self.age[valid] = 0.0
        return self.canvas

    def fresh_fraction(self, max_age_s: float = 2.0) -> float:
        """最近 max_age_s 內更新過的像素比例（全景有多少是新鮮的真畫面）。"""
        return float(np.mean(self.age <= max_age_s))


def coverage(phi_deg: float, spec: PanoSpec | None = None) -> float:
    """偏角 phi 的一張追尾畫面，蓋到全景的比例。"""
    return float(np.mean(Panorama(spec).maps(phi_deg)[2]))
