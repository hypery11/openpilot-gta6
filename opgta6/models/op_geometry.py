"""openpilot 駕駛模型的相機幾何與影像前處理。

座標系（都是右手系）
--------------------
- openpilot device / calib：x 前、y 右、z 下；模型輸出就在 calib 座標，原點在相機。
- openpilot view：x 右、y 下、z 前（針孔相機座標）。
- 本專案 ego：x 前、y 左、z 上（docs/ARCHITECTURE.md），原點在「相機正下方的路面」，
  路面在相機下方 CameraModel.height_m 公尺：ego = (x, -y_calib, height_m - z_calib)。

校正角（roll / pitch / yaw，度）沿用 openpilot 的 rpyCalib（device_from_calib 尤拉角）：
- pitch > 0：鏡頭往下看，道路消失點（地平線）在畫面中心「上方」；等同 ARCHITECTURE 的「俯角」。
- yaw   > 0：鏡頭往左偏，道路消失點在畫面中心「右方」。
- roll  > 0：鏡頭逆時針轉（從相機後方看），畫面裡的水平線右端往下。

前處理
------
openpilot 的 modeld 把 NV12 影格交給 tinygrad 編譯好的 warp（examples/openpilot/compile_warp.py）：
最近鄰取樣（四捨六入五成雙）、座標超出就夾在邊界（重複邊緣像素）、Y 512×256、U/V 256×128，
再排成 6 通道 [Y00, Y10, Y01, Y11, U, V]（128×256）。兩個視角（narrow = medmodel、
wide = sbigmodel）各 warp 一次，疊成 new_img (2, 6, 128, 256) uint8。沒有廣角鏡頭的車
（以及 openpilot 模擬器的單鏡頭模式）兩個視角都從同一張影格、同一組內參裁切，這裡也一樣。

FramePacker 把每個視角的取樣位置預先算成整數索引，每張影格只做一次 numpy gather，
結果與 op_vendor/warp.py（逐行移植的參考實作）逐位元相同（見 tests/test_openpilot_preprocess.py）。
"""

from __future__ import annotations

import dataclasses
import math
from dataclasses import dataclass
from typing import Any

import numpy as np

from .op_vendor.transformations.camera import (
    get_calib_from_vp,
    view_frame_from_device_frame,
)
from .op_vendor.transformations.model import (
    MEDMODEL_INPUT_SIZE,
    get_warp_matrix,
)
from .op_vendor.transformations.orientation import rot_from_euler

MODEL_W, MODEL_H = MEDMODEL_INPUT_SIZE  # 512, 256（narrow 與 wide 視角大小相同）
HEIGHT_INIT_M = 1.22  # openpilot calibrationd 的預設相機高度

# 單一影格內的 YUV 版面
LAYOUT_NV12 = "nv12"  # Y 平面 + UV 交錯（openpilot camerad / Remote Play 解碼器）
LAYOUT_I420 = "i420"  # Y + U + V 三個平面（cv2.COLOR_BGR2YUV_I420）


@dataclass(frozen=True)
class CameraModel:
    """來源相機（遊戲畫面或行車記錄器）的針孔模型與安裝角度。"""

    width: int
    height: int
    fx: float
    fy: float
    cx: float
    cy: float
    height_m: float = HEIGHT_INIT_M  # 相機離地高度：畫路徑、ego 座標 z 用
    roll_deg: float = 0.0
    pitch_deg: float = 0.0  # +：往下看（地平線在畫面中心上方）
    yaw_deg: float = 0.0  # +：往左偏（消失點在畫面中心右方）
    name: str = ""

    # ---------- 建構 ----------
    @classmethod
    def from_hfov(
        cls,
        width: int,
        height: int,
        hfov_deg: float,
        *,
        height_m: float = HEIGHT_INIT_M,
        roll_deg: float = 0.0,
        pitch_deg: float = 0.0,
        yaw_deg: float = 0.0,
        name: str = "",
    ) -> "CameraModel":
        """方形像素、主點在畫面中心（與 openpilot CameraConfig 相同：cx = w/2, cy = h/2）。"""
        if not 1.0 < hfov_deg < 179.0:
            raise ValueError(f"hfov_deg 不合理：{hfov_deg}")
        f = (width / 2.0) / math.tan(math.radians(hfov_deg) / 2.0)
        return cls(width, height, f, f, width / 2.0, height / 2.0, height_m, roll_deg, pitch_deg, yaw_deg, name)

    @classmethod
    def from_intrinsics(
        cls,
        width: int,
        height: int,
        fx: float,
        fy: float | None = None,
        cx: float | None = None,
        cy: float | None = None,
        **extrinsics: Any,
    ) -> "CameraModel":
        return cls(
            width, height, float(fx), float(fy if fy is not None else fx),
            float(cx if cx is not None else width / 2.0), float(cy if cy is not None else height / 2.0),
            **extrinsics,
        )

    @classmethod
    def comma_ar0231(cls, wide: bool = False, **extrinsics: Any) -> "CameraModel":
        """comma 3/3X 的道路鏡頭（AR0231/OX03C10，1928×1208；f 2648，廣角 567）。"""
        f = 567.0 if wide else 2648.0
        return cls.from_intrinsics(1928, 1208, f, name="comma-ar0231" + ("-wide" if wide else ""), **extrinsics)

    @classmethod
    def comma_os04c10(cls, wide: bool = False, **extrinsics: Any) -> "CameraModel":
        """comma four（mici）OS04C10 道路鏡頭（1344×760；f 1141.5，廣角 425.25）。"""
        f = 567.0 / 4 * 3 if wide else 1522.0 * 3 / 4
        return cls.from_intrinsics(1344, 760, f, name="comma-os04c10" + ("-wide" if wide else ""), **extrinsics)

    @classmethod
    def gta_chase(cls, width: int = 1280, height: int = 720, **kw: Any) -> "CameraModel":
        """模擬器追尾鏡頭預設（ARCHITECTURE.md：離地 2.2 m、俯角 8°、HFOV 70°；車後 6 m 這裡不處理）。"""
        kw = {"height_m": 2.2, "pitch_deg": 8.0, "name": "gta-chase"} | kw
        return cls.from_hfov(width, height, 70.0, **kw)

    @classmethod
    def gta_hood(cls, width: int = 1280, height: int = 720, **kw: Any) -> "CameraModel":
        """模擬器引擎蓋鏡頭預設（離地 1.2 m、俯角 0°、HFOV 60°）。"""
        kw = {"height_m": 1.2, "pitch_deg": 0.0, "name": "gta-hood"} | kw
        return cls.from_hfov(width, height, 60.0, **kw)

    # ---------- 屬性 ----------
    @property
    def K(self) -> np.ndarray:
        return np.array([[self.fx, 0.0, self.cx], [0.0, self.fy, self.cy], [0.0, 0.0, 1.0]])

    @property
    def rpy_rad(self) -> np.ndarray:
        """openpilot rpyCalib（device_from_calib 尤拉角，rad）。"""
        return np.radians([self.roll_deg, self.pitch_deg, self.yaw_deg])

    @property
    def hfov_deg(self) -> float:
        return math.degrees(2.0 * math.atan(self.width / 2.0 / self.fx))

    @property
    def vfov_deg(self) -> float:
        return math.degrees(2.0 * math.atan(self.height / 2.0 / self.fy))

    def replace(self, **changes: Any) -> "CameraModel":
        return dataclasses.replace(self, **changes)

    def scaled(self, width: int, height: int) -> "CameraModel":
        """同一顆相機縮放到另一個解析度（視角不變）。"""
        if (width, height) == (self.width, self.height):
            return self
        sx, sy = width / self.width, height / self.height
        return dataclasses.replace(
            self, width=width, height=height, fx=self.fx * sx, fy=self.fy * sy, cx=self.cx * sx, cy=self.cy * sy
        )

    def with_vanishing_point(self, u: float, v: float) -> "CameraModel":
        """用畫面上道路消失點 (u, v)（像素）設定 pitch / yaw（openpilot get_calib_from_vp；roll 不變）。"""
        _, pitch, yaw = get_calib_from_vp(np.array([u, v], dtype=np.float64), self.K)
        return dataclasses.replace(self, pitch_deg=math.degrees(pitch), yaw_deg=math.degrees(yaw))

    def vanishing_point(self) -> tuple[float, float]:
        """calib 正前方（道路方向）投影到畫面的位置（像素）。"""
        uv = project_calib(self, np.array([[1e4, 0.0, 0.0]]))[0]
        return float(uv[0]), float(uv[1])

    def to_dict(self) -> dict[str, Any]:
        d = dataclasses.asdict(self)
        d["hfov_deg"] = round(self.hfov_deg, 4)
        return d

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "CameraModel":
        names = {f.name for f in dataclasses.fields(cls)}
        return cls(**{k: v for k, v in d.items() if k in names})


# ---------------------------------------------------------------------------
# warp 矩陣與投影
# ---------------------------------------------------------------------------
def model_warp_matrices(cam: CameraModel) -> np.ndarray:
    """(2, 3, 3) float32：模型像素 → 來源像素。[0] narrow（medmodel），[1] wide（sbigmodel）。

    與 modeld 單鏡頭模式相同：兩個視角用同一組來源內參 cam.K 與同一組 rpyCalib。
    """
    rpy = cam.rpy_rad
    K = cam.K
    return np.stack(
        [get_warp_matrix(rpy, K, False), get_warp_matrix(rpy, K, True)]
    ).astype(np.float32)


def calib_to_ego(points_calib: np.ndarray, height_m: float) -> np.ndarray:
    """openpilot calib（x 前 y 右 z 下，原點在相機）→ 專案 ego（x 前 y 左 z 上，原點在路面）。"""
    p = np.asarray(points_calib, dtype=np.float64)
    out = np.empty_like(p)
    out[..., 0] = p[..., 0]
    out[..., 1] = -p[..., 1]
    out[..., 2] = height_m - p[..., 2]
    return out


def ego_to_calib(points_ego: np.ndarray, height_m: float) -> np.ndarray:
    p = np.asarray(points_ego, dtype=np.float64)
    out = np.empty_like(p)
    out[..., 0] = p[..., 0]
    out[..., 1] = -p[..., 1]
    out[..., 2] = height_m - p[..., 2]
    return out


def project_calib(cam: CameraModel, points_calib: np.ndarray, min_depth: float = 0.1) -> np.ndarray:
    """calib 座標點 (..., 3) → 來源影像像素 (..., 2)；相機後方（深度 < min_depth）回傳 NaN。

    與 openpilot UI（augmented_road_view.py）相同：K @ view_from_device @ device_from_calib。
    """
    p = np.asarray(points_calib, dtype=np.float64)
    shape = p.shape[:-1]
    p = p.reshape(-1, 3)
    view_from_calib = view_frame_from_device_frame @ rot_from_euler(cam.rpy_rad)
    pv = p @ view_from_calib.T  # view 座標：z 是深度
    uvw = pv @ cam.K.T
    with np.errstate(divide="ignore", invalid="ignore"):
        uv = uvw[:, :2] / uvw[:, 2:3]
    uv[~(pv[:, 2] >= min_depth)] = np.nan
    return uv.reshape(*shape, 2)


def project_ego(cam: CameraModel, points_ego: np.ndarray, min_depth: float = 0.1) -> np.ndarray:
    """專案 ego 座標點 (..., 3) → 來源影像像素 (..., 2)。"""
    return project_calib(cam, ego_to_calib(points_ego, cam.height_m), min_depth)


def horizon_line(cam: CameraModel, half_width_rad: float = 0.6, n: int = 9) -> np.ndarray:
    """calib 地平線（道路平面無窮遠處）在來源影像上的點列 (n, 2)。"""
    s = np.tan(np.linspace(-half_width_rad, half_width_rad, n))
    pts = np.stack([np.full(n, 1e5), s * 1e5, np.zeros(n)], axis=1)
    return project_calib(cam, pts)


def model_view_outline(cam: CameraModel, view: int, n_per_edge: int = 8) -> np.ndarray:
    """模型視角（0 = narrow, 1 = wide）的邊框在來源影像上的位置 (4*n, 2)，調 FOV / pitch 用。"""
    M = model_warp_matrices(cam)[view].astype(np.float64)
    w, h = MODEL_W - 1, MODEL_H - 1
    t = np.linspace(0, 1, n_per_edge, endpoint=False)
    edges = [
        np.stack([t * w, np.zeros_like(t)], 1),
        np.stack([np.full_like(t, w), t * h], 1),
        np.stack([(1 - t) * w, np.full_like(t, h)], 1),
        np.stack([np.zeros_like(t), (1 - t) * h], 1),
    ]
    pts = np.concatenate(edges)
    uvw = np.concatenate([pts, np.ones((len(pts), 1))], 1) @ M.T
    return uvw[:, :2] / uvw[:, 2:3]


@dataclass(frozen=True)
class VirtualHood:
    """虛擬車頭鏡頭：把追尾（第三人稱）鏡頭的畫面，用「路面」單應性重新投影成裝在車頭、離地 virt_height_m 的
    行車記錄器視角，再交給 openpilot（它是用擋風玻璃視角訓練的）。

    來源鏡頭（CameraModel：內參、離地高度、俯角）在車身座標 x = src_x_m（追尾鏡頭在車後 → 負值）；
    虛擬鏡頭在 x = virt_x_m、離地 virt_height_m、與車身同向（rpy = 0，即 openpilot 的 calib 座標）。
    模型像素的視線往下打到路面 → 取那個路面點在來源鏡頭的位置；往上（地平線以上）→ 視為無窮遠，只差旋轉
    （兩種在地平線處連續）。路面上的東西（車道線、路緣、路面）幾何正確；高於路面的物體（車、樹）會被拉長；
    虛擬鏡頭前方約 10 m 內的路面被自車擋住（來源畫面裡是自己的車頂）。
    """

    src_x_m: float
    virt_x_m: float = 0.5
    virt_height_m: float = HEIGHT_INIT_M


def virtual_hood_maps(src: CameraModel, vh: VirtualHood, w: int, h: int, uv: bool = False) -> np.ndarray:
    """(2, 2, H, W) float32：模型像素 → 來源像素 (sx, sy)；[0] narrow（medmodel）、[1] wide（sbigmodel）。

    uv=True 時是 UV 平面（模型與來源都半解析度），與 FramePacker 對 3×3 矩陣乘 UV_SCALE 的做法一致：
    取模型 Y 平面 (2x, 2y) 的對應點再除以 2。投影失敗（理論上不會發生）的點給一個畫面外的座標。
    """
    from .op_vendor.transformations.model import calib_from_medmodel, calib_from_sbigmodel

    k = 2 if uv else 1
    W_m, H_m = MODEL_W // k, MODEL_H // k
    xs = np.arange(W_m, dtype=np.float64) * k
    ys = np.arange(H_m, dtype=np.float64) * k
    X, Y = np.meshgrid(xs, ys)
    pix = np.stack([X, Y, np.ones_like(X)], -1)  # (H, W, 3)
    out = np.empty((2, 2, H_m, W_m), np.float32)
    for v, cfm in enumerate((calib_from_medmodel, calib_from_sbigmodel)):
        ray = pix @ np.asarray(cfm, np.float64).T  # calib：x 前、y 右、z 下
        rz = ray[..., 2]
        ground = rz > 1e-9
        s_far = 1e4 / np.linalg.norm(ray, axis=-1)
        s = np.where(ground, vh.virt_height_m / np.where(ground, rz, 1.0), s_far)
        s = np.minimum(s, s_far)  # 太接近地平線的路面點也當成遠處
        P = ray * s[..., None]  # 相對虛擬鏡頭（calib）
        # → 以「來源鏡頭正下方路面」為原點的 ego 座標（x 前、y 左、z 上）
        ego = np.stack([P[..., 0] + vh.virt_x_m - vh.src_x_m, -P[..., 1], vh.virt_height_m - P[..., 2]], -1)
        uvs = project_ego(src, ego)
        sx = uvs[..., 0] * (w / src.width) / k
        sy = uvs[..., 1] * (h / src.height) / k
        out[v, 0] = np.nan_to_num(sx, nan=-1e6, posinf=-1e6, neginf=-1e6)
        out[v, 1] = np.nan_to_num(sy, nan=-1e6, posinf=-1e6, neginf=-1e6)
    return out


def _round_clip(sx: np.ndarray, sy: np.ndarray, w_src: int, h_src: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """與 nn_source_coords 相同的取整（四捨六入五成雙）與夾邊。"""
    xr = np.round(sx.astype(np.float32))
    yr = np.round(sy.astype(np.float32))
    inb = (xr >= 0) & (xr <= w_src - 1) & (yr >= 0) & (yr <= h_src - 1)
    return xr.clip(0, w_src - 1).astype(np.intp), yr.clip(0, h_src - 1).astype(np.intp), inb


# ---------------------------------------------------------------------------
# 影格 → new_img
# ---------------------------------------------------------------------------
def nn_source_coords(
    M: np.ndarray, w_dst: int, h_dst: int, w_src: int, h_src: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """tinygrad warp_perspective_tinygrad 的取樣座標：回傳 (xi, yi, in_bounds)，形狀 (h_dst, w_dst)。

    float32 運算、四捨六入五成雙、夾在 [0, w-1] × [0, h-1]，與 op_vendor/warp.py 相同。
    """
    M = np.asarray(M, dtype=np.float32)
    x = np.arange(w_dst, dtype=np.float32)[None, :]
    y = np.arange(h_dst, dtype=np.float32)[:, None]
    sx = M[0, 0] * x + M[0, 1] * y + M[0, 2]
    sy = M[1, 0] * x + M[1, 1] * y + M[1, 2]
    sw = M[2, 0] * x + M[2, 1] * y + M[2, 2]
    with np.errstate(divide="ignore", invalid="ignore"):
        sx = sx / sw
        sy = sy / sw
    xr = np.round(sx)
    yr = np.round(sy)
    xr = np.where(np.isfinite(xr), xr, 0)  # 退化的 homography（sw = 0）時避免 NaN 轉整數
    yr = np.where(np.isfinite(yr), yr, 0)
    inb = (xr >= 0) & (xr <= w_src - 1) & (yr >= 0) & (yr <= h_src - 1)
    xi = xr.clip(0, w_src - 1).astype(np.intp)
    yi = yr.clip(0, h_src - 1).astype(np.intp)
    return xi, yi, inb


UV_SCALE = np.array([[1.0, 1.0, 0.5], [1.0, 1.0, 0.5], [2.0, 2.0, 1.0]], dtype=np.float32)


class FramePacker:
    """把一張來源影格（NV12 或 BGR）做成模型輸入 new_img (2, 6, 128, 256) uint8。

    取樣索引依（版面、寬、高）快取；影格解析度與 cam 不同時，假設是同一顆相機縮放（視角不變）。
    """

    def __init__(self, cam: CameraModel, vhood: VirtualHood | None = None) -> None:
        self.cam = cam
        self.vhood = vhood  # 有給 → 用虛擬車頭鏡頭的逐像素對應表，而不是 3×3 旋轉單應性
        self.M = model_warp_matrices(cam)  # 以 cam.width × cam.height 的像素為準
        self._cache: dict[tuple, np.ndarray] = {}
        self.coverage: tuple[float, float] = (1.0, 1.0)  # 最後一次索引的「取樣落在畫面內」比例

    def warp_matrices_for(self, w: int, h: int) -> np.ndarray:
        """來源解析度不同時把 M 換到 w × h 的像素座標。"""
        if (w, h) == (self.cam.width, self.cam.height):
            return self.M
        S = np.diag([w / self.cam.width, h / self.cam.height, 1.0]).astype(np.float32)
        return np.einsum("ij,vjk->vik", S, self.M).astype(np.float32)

    def index_map(
        self, layout: str, w: int, h: int, stride: int | None = None, uv_offset: int | None = None
    ) -> np.ndarray:
        """(2, 6, 128, 256) 索引，指向影格的一維 byte 陣列。"""
        stride = w if stride is None else stride
        key = (layout, w, h, stride, uv_offset)
        idx = self._cache.get(key)
        if idx is not None:
            return idx
        if w % 2 or h % 2:
            raise ValueError(f"YUV420 影格寬高必須是偶數：{w}×{h}")
        Ms = self.warp_matrices_for(w, h)
        if self.vhood is not None:
            maps_y = virtual_hood_maps(self.cam, self.vhood, w, h)
            maps_uv = virtual_hood_maps(self.cam, self.vhood, w, h, uv=True)
        idx = np.empty((2, 6, MODEL_H // 2, MODEL_W // 2), dtype=np.intp)
        cover = []
        for v in range(2):
            if self.vhood is not None:
                xi, yi, inb = _round_clip(maps_y[v, 0], maps_y[v, 1], w, h)
            else:
                xi, yi, inb = nn_source_coords(Ms[v], MODEL_W, MODEL_H, w, h)
            iy = yi * stride + xi
            idx[v, 0] = iy[0::2, 0::2]
            idx[v, 1] = iy[1::2, 0::2]
            idx[v, 2] = iy[0::2, 1::2]
            idx[v, 3] = iy[1::2, 1::2]
            if self.vhood is not None:
                xu, yu, _ = _round_clip(maps_uv[v, 0], maps_uv[v, 1], w // 2, h // 2)
            else:
                xu, yu, _ = nn_source_coords(Ms[v] * UV_SCALE, MODEL_W // 2, MODEL_H // 2, w // 2, h // 2)
            if layout == LAYOUT_NV12:
                base = stride * h if uv_offset is None else uv_offset
                iu = base + yu * stride + 2 * xu
                idx[v, 4] = iu
                idx[v, 5] = iu + 1
            elif layout == LAYOUT_I420:
                if stride != w or uv_offset is not None:
                    raise ValueError("I420 版面不支援 stride / uv_offset")
                iu = w * h + yu * (w // 2) + xu
                idx[v, 4] = iu
                idx[v, 5] = iu + (w // 2) * (h // 2)
            else:
                raise ValueError(f"未知版面 {layout}")
            cover.append(float(inb.mean()))
        self.coverage = (cover[0], cover[1])
        self._cache[key] = idx
        return idx

    # ---------- 對外 ----------
    def pack_flat(self, flat: np.ndarray, layout: str, w: int, h: int, **kw: Any) -> np.ndarray:
        return flat[self.index_map(layout, w, h, **kw)]

    def pack_nv12(self, nv12: np.ndarray, w: int | None = None, h: int | None = None) -> np.ndarray:
        """nv12：形狀 (h*3//2, w) 的 uint8（c4g Frame 的 NV12 版面）。"""
        if w is None or h is None:
            h = nv12.shape[0] * 2 // 3
            w = nv12.shape[1]
        flat = np.ascontiguousarray(nv12).reshape(-1)
        return self.pack_flat(flat, LAYOUT_NV12, w, h)

    def pack_bgr(self, bgr: np.ndarray) -> np.ndarray:
        """BGR → BT.601 limited range I420（與 comma 裝置 ISP 的 YUV 係數相同）→ new_img。"""
        import cv2

        h, w = bgr.shape[:2]
        if w % 2 or h % 2:
            bgr = bgr[: h // 2 * 2, : w // 2 * 2]
            h, w = bgr.shape[:2]
        i420 = cv2.cvtColor(np.ascontiguousarray(bgr), cv2.COLOR_BGR2YUV_I420)
        return self.pack_flat(i420.reshape(-1), LAYOUT_I420, w, h)

    def pack(self, frame: Any) -> np.ndarray:
        """接受 c4g.types.Frame（NV12 或 BGR24）或 BGR ndarray。"""
        from ..protocol import FMT_BGR24, FMT_NV12

        if isinstance(frame, np.ndarray):
            return self.pack_bgr(frame)
        if frame.fmt == FMT_NV12:
            return self.pack_nv12(frame.data, frame.width, frame.height)
        if frame.fmt == FMT_BGR24:
            return self.pack_bgr(frame.data)
        raise ValueError(f"不支援的影格格式 {frame.fmt}")
