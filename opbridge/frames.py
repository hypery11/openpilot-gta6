"""rpbridge 的 1920×1080 NV12 → openpilot（PC 當成 tici）的 1928×1208 對齊 NV12。

不縮放、置中補邊（左右各 4 像素、上下各 64 列）：搭配 openpilot 補丁 OPGTA6_PC_FOCAL=1371（70° 水平視角的焦距），
modeld 的 warp 在執行時用內參與 rpyCalib 計算，畫面完全不需要重新取樣。
可選擇遮掉車頂帶：追尾鏡頭下自己的車就站在模型「近距前車」的位置（報告：自車問題）。
純 numpy，不依賴 openpilot，單元測試直接呼叫。
"""

from __future__ import annotations

import numpy as np

OP_W, OP_H = 1928, 1208


def _align(x: int, a: int) -> int:
    return (x + a - 1) // a * a


def nv12_info(w: int, h: int) -> tuple[int, int, int, int]:
    """與 openpilot system/camerad/cameras/nv12_info.get_nv12_info 相同：(stride, y_height, uv_height, size)。"""
    stride = _align(w, 128)
    y_height = _align(h, 32)
    uv_height = _align(h // 2, 16)
    y_plane = stride * y_height
    uv_plane = stride * uv_height + 4096
    size = y_plane + uv_plane + max(16 * 1024, 8 * stride)
    size = _align(size, 4096)
    size += _align(w, 512) * 512
    size = _align(size, 4096)
    return stride, y_height, uv_height, size


class FramePacker:
    """把來源 NV12（形狀 (h*3/2, w)）放進 openpilot 的對齊緩衝，回傳 bytes。

    mask：來源畫面上的正規化矩形 (x0, y0, x1, y1)；None = 不遮。遮罩區 Y 填 mask_y、UV 填 128（中性灰）。
    """

    def __init__(self, src_w: int = 1920, src_h: int = 1080, dst_w: int = OP_W, dst_h: int = OP_H,
                 mask: tuple[float, float, float, float] | None = None, mask_y: int = 110) -> None:
        if src_w > dst_w or src_h > dst_h:
            raise ValueError(f"來源 {src_w}x{src_h} 比目標 {dst_w}x{dst_h} 大")
        self.src_w, self.src_h, self.dst_w, self.dst_h = src_w, src_h, dst_w, dst_h
        self.stride, self.y_height, self.uv_height, self.size = nv12_info(dst_w, dst_h)
        self.ox = (dst_w - src_w) // 2 // 2 * 2  # UV 交錯排列：水平位移要是偶數
        self.oy = (dst_h - src_h) // 2 // 2 * 2
        self.buf = np.zeros(self.size, np.uint8)
        self.y = self.buf[: self.stride * self.y_height].reshape(self.y_height, self.stride)
        uv0 = self.stride * self.y_height
        self.uv = self.buf[uv0: uv0 + self.stride * self.uv_height].reshape(self.uv_height, self.stride)
        self.y[:] = 16  # 補邊 = 黑（limited range）
        self.uv[:] = 128
        self.mask_y = int(mask_y)
        self.mask_px: tuple[int, int, int, int] | None = None
        self.set_mask(mask)

    def set_mask(self, mask: tuple[float, float, float, float] | None) -> None:
        if mask is None:
            self.mask_px = None
            return
        x0, y0, x1, y1 = mask
        px = (int(round(x0 * self.src_w)) // 2 * 2, int(round(y0 * self.src_h)) // 2 * 2,
              int(round(x1 * self.src_w)) // 2 * 2, int(round(y1 * self.src_h)) // 2 * 2)
        self.mask_px = (max(0, px[0]), max(0, px[1]), min(self.src_w, px[2]), min(self.src_h, px[3]))

    def pack(self, nv12: np.ndarray) -> bytes:
        h, w = self.src_h, self.src_w
        if nv12.shape != (h * 3 // 2, w):
            raise ValueError(f"NV12 形狀 {nv12.shape} 不是 {(h * 3 // 2, w)}")
        oy, ox = self.oy, self.ox
        self.y[oy: oy + h, ox: ox + w] = nv12[:h]
        self.uv[oy // 2: oy // 2 + h // 2, ox: ox + w] = nv12[h:]
        if self.mask_px is not None:
            x0, y0, x1, y1 = self.mask_px
            self.y[oy + y0: oy + y1, ox + x0: ox + x1] = self.mask_y
            self.uv[(oy + y0) // 2: (oy + y1) // 2, ox + x0: ox + x1] = 128
        return self.buf.tobytes()

    def src_to_dst(self, x: float, y: float) -> tuple[float, float]:
        """來源像素座標 → openpilot 緩衝像素座標（驗證地平線位置用）。"""
        return x + self.ox, y + self.oy


# ------------------------------------------------------------------ 虛擬相機（追尾鏡頭 → 擋風玻璃位置的相機）
import math  # noqa: E402
from dataclasses import dataclass  # noqa: E402


@dataclass(frozen=True)
class ChaseCam:
    """遊戲的追尾鏡頭（來源）：x_m = 相對車身中心的前後位置（追尾為負）、離地高、俯角（向下正）、水平視角。"""

    hfov_deg: float = 70.0
    height_m: float = 3.1
    pitch_deg: float = 9.3
    x_m: float = -9.6
    width: int = 1920
    height: int = 1080

    @property
    def focal(self) -> float:
        return 0.5 * self.width / math.tan(math.radians(self.hfov_deg) / 2)


@dataclass(frozen=True)
class VCamSpec:
    """虛擬相機：x_m = 相對車身中心（前正；擋風玻璃約 +1），離地高，俯角（= openpilot 的 rpyCalib pitch）。"""

    x_m: float = 1.0
    height_m: float = 2.2
    pitch_deg: float = 0.0


def _cam_axes(pitch: float) -> np.ndarray:
    """相機座標軸（列 = 右、下、前）在道路座標（x 前、y 左、z 上）中的方向；俯角向下為正。"""
    s, c = math.sin(pitch), math.cos(pitch)
    return np.array([[0.0, -1.0, 0.0], [-s, 0.0, -c], [c, 0.0, -s]])


class VirtualCamera:
    """用地面單應性把追尾鏡頭畫面重投影成「車上」的針孔相機，輸出 openpilot 的 1928×1208 NV12 緩衝。

    地平線以下：視線打到地面（z = 0）的點，投影回追尾鏡頭取樣 → 車道線等路面標線幾何完全正確；
    地平線以上：只做旋轉（無窮遠點，平移無關）→ 天空與遠景正確。兩者在地平線處連續。
    路面以上的物體（前車等）有視差：相機高度不變時只往上拉長一點（30 m 外約 0.4°）。
    追尾鏡頭裡自己的車身蓋住的路面、和來源畫面外的路面，填中性灰（fill_y），再用時間補洞補上。
    自己的車身：預設用 3D 盒子（EGO_BOXES）算視線遮擋；set_ego_rect() 給「來源畫面上的自車框」（YOLO 量到的，
    每台車不同）時改用它 — 不用猜車型，也不會把高車的車頂投影成前方路面上的障礙物。
    虛擬相機焦距 = 來源焦距、主點在中心（= openpilot pc 內參，OPGTA6_PC_FOCAL 不用改）。
    """

    # 自車（相對車身中心，公尺）：(x0, x1, 半寬, 高) 的盒子 — 車廂到擋風玻璃、引擎蓋到前保險桿；偏保守（皮卡、休旅）
    EGO_BOXES = ((-2.7, 0.6, 1.15, 1.95), (0.6, 2.8, 1.15, 1.25))

    def __init__(self, src: ChaseCam, vc: VCamSpec, dst_w: int = OP_W, dst_h: int = OP_H,
                 ego_boxes: tuple[tuple[float, float, float, float], ...] | None = None, fill_y: int = 70,
                 temporal: bool = True, ego_rect: tuple[float, float, float, float] | None = None,
                 dst_focal: float | None = None) -> None:

        self.src, self.vc = src, vc
        self.dst_w, self.dst_h = dst_w, dst_h
        # 預設焦距 = 來源焦距（= openpilot pc 內參）。dst_focal：別的模型要的視角（例：120° 前廣角鏡頭）
        self.f = float(dst_focal) if dst_focal else src.focal
        self.fill_y = int(fill_y)
        self.stride, self.y_height, self.uv_height, self.size = nv12_info(dst_w, dst_h)
        self.buf = np.zeros(self.size, np.uint8)
        self.y = self.buf[: self.stride * self.y_height].reshape(self.y_height, self.stride)
        uv0 = self.stride * self.y_height
        self.uv = self.buf[uv0: uv0 + self.stride * self.uv_height].reshape(self.uv_height, self.stride)
        self.y[:] = 16
        self.uv[:] = 128
        self.T = vc.x_m - src.x_m  # 虛擬相機在來源相機前方幾公尺
        self.ego_boxes = tuple(ego_boxes or self.EGO_BOXES)
        # 模型輸入範圍（地平線上 3°～下 12.9°、左右 ±25°）：fill_frac_model = 其中被填灰的比例（0 = 看不到自己的車）
        self._model_rows = slice(int(0.5 * dst_h - self.f * math.tan(math.radians(3.0 - vc.pitch_deg))),
                                 int(0.5 * dst_h + self.f * math.tan(math.radians(12.9 + vc.pitch_deg))))
        half = int(self.f * math.tan(math.radians(25.0)))
        self._model_cols = slice(dst_w // 2 - half, dst_w // 2 + half)
        self._pending = None  # 背景重建好的表（換俯角、換自車框），下一張 pack 時換上
        self._building = False
        rect = None if ego_rect is None else tuple(float(x) for x in ego_rect)
        self._want = (src, rect)  # 最新要求的幾何（重建中／還沒換上的也算）
        self._install(self._build_maps(src, rect))
        # 時間補洞：被自己車身擋住的路面，用上一張合成畫面依自車運動（地面單應性）推過來補
        self.temporal = temporal
        K = np.array([[self.f, 0.0, 0.5 * dst_w], [0.0, self.f, 0.5 * dst_h], [0.0, 0.0, 1.0]])
        self.G = K @ _cam_axes(math.radians(vc.pitch_deg)) @ np.diag([1.0, 1.0, -vc.height_m])  # 地面 (x, y, 1) → 像素
        self.G_inv = np.linalg.inv(self.G)
        self.comp_y: np.ndarray | None = None
        self.comp_uv: np.ndarray | None = None
        # 補洞淡化：停著（或很慢）時補洞沒有新資訊 → 每張往補洞上緣外的路面顏色淡化 fade 的比例。
        # 2026-11-20 夜間路口：前車開走後，它被當成地面推進補洞的殘影一直留著 → 模型看到 4.7 m 有前車、不肯走。
        # 0.05／張（20 Hz）→ 1 s 剩 36%、3 s 剩 5%；車速超過 fade_dx 公尺／張（0.15 = 3 m/s）就不淡化（推進來的是真的路面）
        self.fade, self.fade_dx = 0.05, 0.15

    # 道路座標 → 來源像素
    def _project_src(self, src: ChaseCam, X, Y, Z, direction: bool = False):
        R = _cam_axes(math.radians(src.pitch_deg))
        if not direction:
            Z = Z - src.height_m
        qx = R[0, 0] * X + R[0, 1] * Y + R[0, 2] * Z
        qy = R[1, 0] * X + R[1, 1] * Y + R[1, 2] * Z
        qz = R[2, 0] * X + R[2, 1] * Y + R[2, 2] * Z
        with np.errstate(divide="ignore", invalid="ignore"):
            u = src.focal * qx / qz + 0.5 * src.width
            v = src.focal * qy / qz + 0.5 * src.height
        return u, v, qz

    def _build_maps(self, src: ChaseCam, rect: tuple[float, float, float, float] | None) -> dict:
        """依來源鏡頭幾何與自車遮擋算 remap 表、補洞遮罩、ROI（約 0.1–0.2 s；只讀參數，可在背景執行緒跑）。"""
        import cv2

        dst_w, dst_h = self.dst_w, self.dst_h
        mx, my, gfill_y = self._map(src, rect, np.arange(dst_w) + 0.0, np.arange(dst_h) + 0.0)
        ux, uy, gfill_uv = self._map(src, rect, 2.0 * np.arange(dst_w // 2) + 0.5, 2.0 * np.arange(dst_h // 2) + 0.5)
        valid = ux > -50
        ux = np.where(valid, (ux - 0.5) / 2.0, -100.0).astype(np.float32)
        uy = np.where(valid, (uy - 0.5) / 2.0, -100.0).astype(np.float32)
        rows = np.nonzero(gfill_y.any(axis=1))[0]
        cols = np.nonzero(gfill_y.any(axis=0))[0]
        roi = (int(cols.min()) // 2 * 2, int(rows.min()) // 2 * 2, min(dst_w, int(cols.max()) // 2 * 2 + 2),
               min(dst_h, int(rows.max()) // 2 * 2 + 2)) if len(rows) else None
        band = None  # 補洞上緣外面一條看得到的路面（補洞淡化的目標顏色）
        if len(rows):
            top = int(rows.min())
            tc = np.nonzero(gfill_y[top])[0]
            r0, r1 = max(0, top - 24), max(1, top - 4)
            if len(tc) and r1 > r0:
                band = (r0 // 2 * 2, r1 // 2 * 2, int(tc.min()) // 2 * 2, int(tc.max()) // 2 * 2 + 2)
        return {"src": src, "rect": rect, "map_y": cv2.convertMaps(mx, my, cv2.CV_16SC2),
                "map_uv": cv2.convertMaps(ux, uy, cv2.CV_16SC2), "gfill_y": gfill_y, "gfill_uv": gfill_uv, "roi": roi,
                "band": band, "fill_frac_model": float(np.mean(mx[self._model_rows, self._model_cols] < -50))}

    def _install(self, m: dict) -> None:
        self.src, self.ego_rect = m["src"], m["rect"]
        self.map_y, self.map_uv = m["map_y"], m["map_uv"]
        self.gfill_y, self.gfill_uv, self.roi = m["gfill_y"], m["gfill_uv"], m["roi"]
        self.band = m.get("band")
        self.fill_frac_model = m["fill_frac_model"]

    @property
    def ego_rect_wanted(self) -> tuple[float, float, float, float] | None:
        """最新要求的自車框（背景重建中的也算）。"""
        return self._want[1]

    @property
    def src_pitch_deg(self) -> float:
        """最新要求的追尾鏡頭俯角（背景重建中的也算，校正迴圈才不會重複修正）。"""
        return self._want[0].pitch_deg

    def _rebuild(self, src: ChaseCam, rect: tuple[float, float, float, float] | None, background: bool) -> bool:
        import threading

        if self._building:
            return False  # 上一次還在重建：呼叫端下次再試
        self._want = (src, rect)
        if not background:
            self._install(self._build_maps(src, rect))
            return True
        self._building = True

        def work() -> None:
            try:
                self._pending = self._build_maps(src, rect)
            finally:
                self._building = False

        threading.Thread(target=work, daemon=True).start()
        return True

    def set_src_pitch(self, pitch_deg: float, background: bool = True) -> bool:
        """換追尾鏡頭的俯角（線上校正用）：背景重建表，下一張 pack 時換上。重建中則忽略、回傳 False。"""
        import dataclasses

        src, rect = self._want
        return self._rebuild(dataclasses.replace(src, pitch_deg=float(pitch_deg)), rect, background)

    def set_ego_rect(self, rect: tuple[float, float, float, float] | None, background: bool = True) -> bool:
        """自車在來源畫面的框（正規化 x0, y0, x1, y1；None = 回到 3D 盒子）：落在框裡的路面當成被車身擋住。"""
        src, _ = self._want
        return self._rebuild(src, None if rect is None else tuple(float(x) for x in rect), background)

    def _occluded(self, src: ChaseCam, X: np.ndarray, Y: np.ndarray) -> np.ndarray:
        """來源相機看地面點 (X, Y)（相對來源相機）的視線，有沒有穿過自車的盒子。"""
        h = src.height_m
        occ = np.zeros(X.shape, bool)
        xc = -src.x_m
        with np.errstate(divide="ignore", invalid="ignore"):
            for bx0, bx1, hw, H in self.ego_boxes:
                x0, x1 = xc + bx0, xc + bx1
                lo = np.maximum(x0, X * (1.0 - H / h))  # 視線高度低於盒頂的起點
                hi = np.minimum(np.minimum(x1, X), np.where(np.abs(Y) > 1e-9, hw * X / np.abs(Y), np.inf))
                occ |= (X > 0) & (lo < hi)
        return occ

    def _map(self, src: ChaseCam, rect: tuple[float, float, float, float] | None, us: np.ndarray,
             vs: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        uu, vv = np.meshgrid(us, vs)
        cx, cy = 0.5 * self.dst_w, 0.5 * self.dst_h
        a = (uu - cx) / self.f
        b = (vv - cy) / self.f
        R = _cam_axes(math.radians(self.vc.pitch_deg))
        dX = a * R[0, 0] + b * R[1, 0] + R[2, 0]
        dY = a * R[0, 1] + b * R[1, 1] + R[2, 1]
        dZ = a * R[0, 2] + b * R[1, 2] + R[2, 2]
        ground = dZ < -1e-3 * np.sqrt(dX * dX + dY * dY)  # 3 km 內的地面
        with np.errstate(divide="ignore", invalid="ignore"):
            s = np.where(ground, -self.vc.height_m / dZ, 0.0)
        gu, gv, gq = self._project_src(src, self.T + s * dX, s * dY, np.zeros_like(s))
        su, sv, sq = self._project_src(src, dX, dY, dZ, direction=True)
        u = np.where(ground, gu, su)
        v = np.where(ground, gv, sv)
        ok = np.where(ground, gq > 0.1, sq > 1e-6)
        w, h = src.width, src.height
        if rect is None:
            on_ego = ground & self._occluded(src, self.T + s * dX, s * dY)
        else:
            x0, y0, x1, y1 = rect
            on_ego = ground & (gu >= x0 * w) & (gu <= x1 * w) & (gv >= y0 * h) & (gv <= y1 * h)
        out_src = ground & ((u < 0) | (u > w - 1) | (v < 0) | (v > h - 1))
        bad = ~ok | on_ego | out_src
        ground_fill = ground & ok & (on_ego | out_src)
        u = np.clip(u, 0, w - 1)  # 天空超出來源上緣：用最上面一列（複製邊緣）
        v = np.clip(v, 0, h - 1)
        u = np.where(bad, -100.0, u).astype(np.float32)
        v = np.where(bad, -100.0, v).astype(np.float32)
        return u, v, ground_fill

    @property
    def ego_x_m(self) -> float:
        """車身中心在虛擬相機座標的 x（openpilot 模型座標）：在相機後方 → 負值。"""
        return -self.vc.x_m

    def reset_fill(self) -> None:
        """丟掉補洞的歷史（例：R3 倒車時鏡頭朝後）：下一張重新用前方路面預先補。"""
        self.comp_y = None
        self.comp_uv = None

    def motion_h(self, dx: float, dpsi: float) -> np.ndarray:
        """新影格像素 → 上一張影格像素（地面點）：虛擬相機前進 dx 公尺、左轉 dpsi 弧度。"""
        c, sn = math.cos(dpsi), math.sin(dpsi)
        M = np.array([[c, -sn, dx * math.cos(0.5 * dpsi)], [sn, c, dx * math.sin(0.5 * dpsi)], [0.0, 0.0, 1.0]])
        return self.G @ M @ self.G_inv

    def yaw_h(self, yaw_deg: float) -> np.ndarray:
        """輸出像素 → 未轉的虛擬相機像素：虛擬相機往右轉 yaw_deg（繞自己的垂直軸；純旋轉 = 單應性，和深度無關）。"""
        a = math.radians(yaw_deg)
        K = np.array([[self.f, 0.0, 0.5 * self.dst_w], [0.0, self.f, 0.5 * self.dst_h], [0.0, 0.0, 1.0]])
        R = np.array([[math.cos(a), 0.0, math.sin(a)], [0.0, 1.0, 0.0], [-math.sin(a), 0.0, math.cos(a)]])
        return K @ R @ np.linalg.inv(K)

    def pack(self, nv12: np.ndarray, motion: tuple[float, float] | None = None, yaw_deg: float = 0.0,
             billboards: list | None = None) -> bytes:
        """motion = (前進公尺, 左轉弧度)：上一張到這一張的自車運動，給時間補洞用；None = 當成沒動。
        yaw_deg = 車頭相對追尾鏡頭的偏角（右正；小地圖箭頭）。彎道裡鏡頭落後車頭（中位 4°、p90 8–17°），沒補償時
        模型量到的「車道相對車頭」角度 ≈ 1.05 × 這個角（2026-11-20 實測，相關 0.8）→ 以為車頭歪了、一直修。
        輸出前把虛擬相機轉到車頭方向（時間補洞仍在鏡頭方向的畫面上做）。
        billboards = billboard_boxes() 的結果：車輛畫成直立平面（不寫進時間補洞的歷史）。"""
        import cv2

        if self._pending is not None:
            m, self._pending = self._pending, None
            self._install(m)
        h, w = self.src.height, self.src.width
        if nv12.shape != (h * 3 // 2, w):
            raise ValueError(f"NV12 形狀 {nv12.shape} 不是 {(h * 3 // 2, w)}")
        y = cv2.remap(nv12[:h], self.map_y[0], self.map_y[1], cv2.INTER_LINEAR,
                      borderMode=cv2.BORDER_CONSTANT, borderValue=self.fill_y)
        uv_src = nv12[h:].reshape(h // 2, w // 2, 2)
        uv = cv2.remap(uv_src, self.map_uv[0], self.map_uv[1], cv2.INTER_LINEAR,
                       borderMode=cv2.BORDER_CONSTANT, borderValue=(128, 128))
        if self.temporal and self.roi is not None:
            if self.comp_y is None:
                self._prefill(y, uv)  # 第一張還沒有歷史：用前方的路面往後平移補（灰色一塊會被當成前車）
            if self.comp_y is not None:
                H = self.motion_h(*(motion or (0.0, 0.0)))
                x0, y0, x1, y1 = self.roi
                T = np.array([[1.0, 0.0, x0], [0.0, 1.0, y0], [0.0, 0.0, 1.0]])
                wy = cv2.warpPerspective(self.comp_y, H @ T, (x1 - x0, y1 - y0), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                                         borderMode=cv2.BORDER_CONSTANT, borderValue=self.fill_y)
                m = self.gfill_y[y0:y1, x0:x1]
                y[y0:y1, x0:x1][m] = wy[m]
                S = np.array([[2.0, 0.0, 0.5], [0.0, 2.0, 0.5], [0.0, 0.0, 1.0]])
                ux0, uy0, ux1, uy1 = x0 // 2, y0 // 2, x1 // 2, y1 // 2
                Tuv = np.array([[1.0, 0.0, ux0], [0.0, 1.0, uy0], [0.0, 0.0, 1.0]])
                wuv = cv2.warpPerspective(self.comp_uv, np.linalg.inv(S) @ H @ S @ Tuv, (ux1 - ux0, uy1 - uy0),
                                          flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_CONSTANT,
                                          borderValue=(128, 128))
                muv = self.gfill_uv[uy0:uy1, ux0:ux1]
                uv[uy0:uy1, ux0:ux1][muv] = wuv[muv]
                a = self.fade * max(0.0, 1.0 - abs((motion or (0.0, 0.0))[0]) / self.fade_dx)
                if a > 0 and self.band is not None:
                    self._fade_fill(y, uv, a)
            self.comp_y, self.comp_uv = y, uv
        if billboards:
            y, uv = y.copy(), uv.copy()  # 補洞歷史只留地面（直立平面被當成地面推過去會拖影）
            self._render_billboards(y, uv, nv12, billboards)
        if abs(yaw_deg) >= 0.2:
            H = self.yaw_h(yaw_deg)
            S = np.array([[2.0, 0.0, 0.5], [0.0, 2.0, 0.5], [0.0, 0.0, 1.0]])
            y = cv2.warpPerspective(y, H, (self.dst_w, self.dst_h), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                                    borderMode=cv2.BORDER_CONSTANT, borderValue=self.fill_y)
            uv = cv2.warpPerspective(uv, np.linalg.inv(S) @ H @ S, (self.dst_w // 2, self.dst_h // 2),
                                     flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_CONSTANT,
                                     borderValue=(128, 128))
        self.y[: self.dst_h, : self.dst_w] = y
        self.uv[: self.dst_h // 2, : self.dst_w] = uv.reshape(self.dst_h // 2, self.dst_w)
        return self.buf.tobytes()

    def _fade_fill(self, y: np.ndarray, uv: np.ndarray, a: float) -> None:
        """補洞區往「補洞上緣外的路面」平均顏色淡化 a（0–1）。"""
        r0, r1, c0, c1 = self.band
        x0, y0, x1, y1 = self.roi

        def toward(arr: np.ndarray, target) -> np.ndarray:
            # 每張至少走 1 個灰階（只乘比例的話，差 1/a 以內會因為取整數卡住不動）
            d = np.asarray(target, np.float32) - arr.astype(np.float32)
            step = np.sign(d) * np.maximum(np.minimum(1.0, np.abs(d)), np.abs(d) * a)
            return np.clip(arr + np.rint(step), 0, 255).astype(np.uint8)

        sub = y[y0:y1, x0:x1]
        np.copyto(sub, toward(sub, float(np.mean(y[r0:r1, c0:c1]))), where=self.gfill_y[y0:y1, x0:x1])
        ux0, uy0, ux1, uy1 = x0 // 2, y0 // 2, x1 // 2, y1 // 2
        suv = uv[uy0:uy1, ux0:ux1]
        target_uv = uv[r0 // 2:r1 // 2, c0 // 2:c1 // 2].reshape(-1, 2).mean(axis=0)
        np.copyto(suv, toward(suv, target_uv), where=self.gfill_uv[uy0:uy1, ux0:ux1][..., None])

    def _prefill(self, y: np.ndarray, uv: np.ndarray) -> None:
        """第一張還沒有歷史：把前方 12 m、24 m 看得到的路面沿地面往後平移，補進被車身擋住的地方
        （等於假裝已經往前開了一段）。直路上車道線會接起來；灰色一塊會被當成 10–20 m 外的前車。"""
        import cv2

        x0, y0, x1, y1 = self.roi
        T = np.array([[1.0, 0.0, x0], [0.0, 1.0, y0], [0.0, 0.0, 1.0]])
        S = np.array([[2.0, 0.0, 0.5], [0.0, 2.0, 0.5], [0.0, 0.0, 1.0]])
        ux0, uy0, ux1, uy1 = x0 // 2, y0 // 2, x1 // 2, y1 // 2
        Tuv = np.array([[1.0, 0.0, ux0], [0.0, 1.0, uy0], [0.0, 0.0, 1.0]])
        m = self.gfill_y[y0:y1, x0:x1].copy()
        muv = self.gfill_uv[uy0:uy1, ux0:ux1].copy()
        for L in (12.0, 24.0, 36.0):
            if not m.any():
                break
            H = self.motion_h(L, 0.0)
            wy = cv2.warpPerspective(y, H @ T, (x1 - x0, y1 - y0), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                                     borderMode=cv2.BORDER_REPLICATE)
            ok = cv2.warpPerspective((~self.gfill_y).astype(np.uint8), H @ T, (x1 - x0, y1 - y0),
                                     flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_CONSTANT,
                                     borderValue=0).astype(bool)
            take = m & ok
            y[y0:y1, x0:x1][take] = wy[take]
            m &= ~take
            Huv = np.linalg.inv(S) @ H @ S
            wuv = cv2.warpPerspective(uv, Huv @ Tuv, (ux1 - ux0, uy1 - uy0), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                                      borderMode=cv2.BORDER_REPLICATE)
            okuv = cv2.warpPerspective((~self.gfill_uv).astype(np.uint8), Huv @ Tuv, (ux1 - ux0, uy1 - uy0),
                                       flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_CONSTANT,
                                       borderValue=0).astype(bool)
            tuv = muv & okuv
            uv[uy0:uy1, ux0:ux1][tuv] = wuv[tuv]
            muv &= ~tuv

    # ---------------------------------------------------------------- 車輛直立平面（billboard）
    def billboard_boxes(self, dets, ego: tuple[float, float, float, float], w: int, h: int,
                        max_d: float = 70.0) -> list[tuple[float, float, float, float, float]]:
        """YOLO 結果 → [(x0, y0, x1, y1, d)]：來源像素框 + 離追尾鏡頭的水平距離（m），由遠到近。
        地面投影把離地的東西攤平：10–30 m 外的前車在虛擬相機裡只剩真實高度的 61–74%、像一塊路面補丁
        （research_notes/virtual camera view synthesis）。距離同 AEB：看得到接地點用地面幾何；
        被自己的車擋住（左右大半在自車框內、框底在車頂以下）用寬度比。自己的車、在虛擬相機後面的東西不畫。"""
        from opbridge.aeb import AebConfig, Cam as AebCam, _inside, _iou

        src = self.src
        cfg = AebConfig()
        cam = AebCam(focal=src.focal * w / src.width, width=w, height=h, height_m=src.height_m, pitch_deg=src.pitch_deg)
        d_rear = cam.ground_dist(ego[3] * h)
        if not math.isfinite(d_rear):
            return []
        ego_w_px = max(1.0, (ego[2] - ego[0]) * w)
        out = []
        for name, conf, (x0, y0, x1, y1) in dets:
            if conf < cfg.conf or name not in ("car", "truck", "bus", "person", "motorcycle", "bicycle"):
                continue
            box = (x0 / w, y0 / h, x1 / w, y1 / h)
            if _iou(box, ego) > 0.35 or (box[3] >= ego[3] - 0.03 and abs(0.5 * (box[0] + box[2]) - 0.5 * (ego[0] + ego[2])) < 0.08):
                continue  # 自己的車
            if _inside(box, ego) > 0.6:
                continue  # 大半在自己的車框裡（車頂上的東西、後車窗裡的人）：2026-11-20 被當成 41 m 外的車，貼在正前方路面
            cx = 0.5 * (x0 + x1)
            ov = max(0.0, min(x1, ego[2] * w) - max(x0, ego[0] * w)) / max(1.0, min(x1 - x0, (ego[2] - ego[0]) * w))
            under_roof = y1 >= ego[1] * h and ego[0] * w <= cx <= ego[2] * w and ov >= cfg.hidden_overlap
            hidden = under_roof and (y1 >= (ego[1] + cfg.hidden_margin) * h or (y1 - y0) < cfg.truncated_hw * (x1 - x0))
            if hidden and name in ("car", "truck", "bus"):
                d = d_rear * ego_w_px / max(1.0, x1 - x0)
            elif hidden or y1 > (ego[3] + 0.02) * h:
                continue  # 被擋住的人／在旁邊或後面
            else:
                d = cam.ground_dist(y1)
            # 換回這支來源相機的像素（YOLO 跑在同一張畫面上：w、h 和 src 一樣）
            if not math.isfinite(d) or d > max_d or d < self.T + 1.0:
                continue
            out.append((x0 * src.width / w, y0 * src.height / h, x1 * src.width / w, y1 * src.height / h, float(d),
                        bool(hidden)))
        out.sort(key=lambda b: -b[4])
        return out

    def _src_ray_at(self, u: float, v: float, d: float) -> tuple[float, float, float]:
        """來源像素 (u, v) 的視線在水平距離 d 處的道路座標點 (X, Y, Z)（X 前、Y 左、Z 離地）。"""
        src = self.src
        R = _cam_axes(math.radians(src.pitch_deg))
        rc = np.array([(u - 0.5 * src.width) / src.focal, (v - 0.5 * src.height) / src.focal, 1.0])
        dr = R.T @ rc  # 道路座標的方向
        s = d / dr[0]
        return d, float(s * dr[1]), float(src.height_m + s * dr[2])

    def _dst_of(self, X: float, Y: float, Z: float) -> tuple[float, float] | None:
        R = _cam_axes(math.radians(self.vc.pitch_deg))
        q = R @ np.array([X - self.T, Y, Z - self.vc.height_m])
        if q[2] <= 0.3:
            return None
        return self.f * q[0] / q[2] + 0.5 * self.dst_w, self.f * q[1] / q[2] + 0.5 * self.dst_h

    def _render_billboards(self, y: np.ndarray, uv: np.ndarray, nv12: np.ndarray, boxes) -> None:
        """每個框 = 豎在距離 d、垂直於前方的平面：四個角 → 虛擬相機 → 平面單應性，把來源框內的畫面貼上去。
        框底被自己的車擋住的：從框底往下到地面補一段（複製框底那一條，看起來是車身下半部），不留一塊浮在空中的車。"""
        import cv2

        src = self.src
        sh, sw = src.height, src.width
        src_y = nv12[:sh]
        src_uv = nv12[sh:].reshape(sh // 2, sw // 2, 2)
        S = np.array([[2.0, 0.0, 0.5], [0.0, 2.0, 0.5], [0.0, 0.0, 1.0]])
        S_inv = np.linalg.inv(S)
        for x0, y0, x1, y1, d, hidden in boxes:
            pts3 = [self._src_ray_at(u, v, d) for u, v in ((x0, y0), (x1, y0), (x1, y1), (x0, y1))]
            if min(p[2] for p in pts3) < -0.5 or max(p[2] for p in pts3) > 5.0:
                continue  # 平面跑到地底下或高得不像車：距離和框對不起來（誤檢、遮擋），不畫
            quads = [((x0, y0, x1, y1), pts3)]
            if hidden and pts3[3][2] > 0.2:  # 框底離地：往下補到地面（取框底 2 列拉長）
                ext = [pts3[3][:2] + (pts3[3][2],), pts3[2][:2] + (pts3[2][2],),
                       (pts3[2][0], pts3[2][1], 0.0), (pts3[3][0], pts3[3][1], 0.0)]
                ext = [ext[0], ext[1], ext[2], ext[3]]
                quads.append(((x0, max(y0, y1 - 2.0), x1, y1), ext))
            for (sx0, sy0, sx1, sy1), p3 in quads:
                dst = [self._dst_of(*p) for p in p3]
                if any(q is None for q in dst):
                    continue
                dpts = np.array(dst, np.float32)
                bx0, by0 = max(0, int(math.floor(dpts[:, 0].min()))), max(0, int(math.floor(dpts[:, 1].min())))
                bx1 = min(self.dst_w, int(math.ceil(dpts[:, 0].max())) + 1)
                by1 = min(self.dst_h, int(math.ceil(dpts[:, 1].max())) + 1)
                if bx1 - bx0 < 2 or by1 - by0 < 2:
                    continue
                spts = np.array([[sx0, sy0], [sx1, sy0], [sx1, sy1], [sx0, sy1]], np.float32)
                H = cv2.getPerspectiveTransform(dpts, spts)  # 輸出 → 來源
                T = np.array([[1.0, 0.0, bx0], [0.0, 1.0, by0], [0.0, 0.0, 1.0]])
                patch = cv2.warpPerspective(src_y, H @ T, (bx1 - bx0, by1 - by0),
                                            flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE)
                m = np.zeros((by1 - by0, bx1 - bx0), np.uint8)
                cv2.fillConvexPoly(m, np.round(dpts - [bx0, by0]).astype(np.int32), 1)
                mb = m.astype(bool)
                y[by0:by1, bx0:bx1][mb] = patch[mb]
                ux0, uy0, ux1, uy1 = bx0 // 2, by0 // 2, (bx1 + 1) // 2, (by1 + 1) // 2
                Tuv = np.array([[1.0, 0.0, ux0], [0.0, 1.0, uy0], [0.0, 0.0, 1.0]])
                puv = cv2.warpPerspective(src_uv, S_inv @ H @ S @ Tuv, (ux1 - ux0, uy1 - uy0),
                                          flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE)
                muv = np.zeros((uy1 - uy0, ux1 - ux0), np.uint8)
                cv2.fillConvexPoly(muv, np.round((dpts - 0.5) / 2.0 - [ux0, uy0]).astype(np.int32), 1)
                mu = muv.astype(bool)
                uv[uy0:uy1, ux0:ux1][mu] = puv[mu]

    def ground_to_dst(self, x: float, y: float) -> tuple[float, float]:
        """虛擬相機座標的地面點（x 前、y 左，公尺）→ 輸出像素（測試／除錯用）。"""
        R = _cam_axes(math.radians(self.vc.pitch_deg))
        d = np.array([x, y, -self.vc.height_m])
        q = R @ d
        return self.f * q[0] / q[2] + 0.5 * self.dst_w, self.f * q[1] / q[2] + 0.5 * self.dst_h

    def ground_to_src(self, x: float, y: float) -> tuple[float, float]:
        """同一個地面點（虛擬相機座標）在來源畫面的像素。"""
        u, v, _ = self._project_src(self.src, np.array([x + self.T]), np.array([y]), np.array([0.0]))
        return float(u[0]), float(v[0])


class SendPacer:
    """送給 openpilot 的畫面之間至少隔 gap_s、慢了也不追趕（不連送）。

    modeld 只要跳過一張 VisionIPC 畫面，那一筆 cameraOdometry 就標成 invalid（vipc_dropped_frames ≥ 1）→ locationd
    inputsOK=False → 下游 invalid → selfdrived commIssue（「TAKE CONTROL IMMEDIATELY」）。2026-11-20 實測：
    Ratekeeper 追趕時連送兩張（間隔 19 ms），大模型每張 ~34 ms → 12% 跳號、待命時兩成時間在報錯；
    改成送出前等到距上一張 ≥ 48 ms 後歸零。GTA6 遊戲 30 fps，所以實際是穩定的每兩張送一張（~15 Hz）。"""

    def __init__(self, gap_s: float = 0.048) -> None:
        self.gap_s = gap_s
        self.last: float | None = None

    def wait_s(self, now: float) -> float:
        return 0.0 if self.last is None else max(0.0, self.last + self.gap_s - now)

    def sent(self, now: float) -> float:
        """記錄送出時間，回傳和上一張的間隔（s，第一張 0）。"""
        gap = 0.0 if self.last is None else now - self.last
        self.last = now
        return gap

