"""傳統車道線偵測：逆透視（鳥瞰）→ 白／黃色＋局部對比（邊緣對）遮罩 → 滑動視窗 → 二次擬合。

輸出（自車座標，x 向前、y 向左）：
- lateral_offset_m：車道中心相對自車（自車中心 x = 0 處）的橫向位置，左正（車道中心在車子左邊 → 正）
- heading_rad：車道方向相對車頭，左正
- curvature：車道曲率 1/m，左正
與 opgta6/control/lateral.py 的 lane_to_path 慣例一致：y(x) = offset + tan(heading)·x + ½·curvature·x²。

追尾鏡頭下自車會擋住畫面下方中央：依 CameraModel 投影出自車外形，鳥瞰圖中被擋住的格點不採用；
車子正前方約 3–15 m 被車身擋住，滑動視窗會沿斜率外插跨過這段空白。
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Any

import cv2
import numpy as np

from .camera_model import BEVGrid, CameraModel, EgoCarBox, exclusion_mask


@dataclass
class LaneConfig:
    # 鳥瞰範圍與解析度（自車座標）
    x_range_m: tuple[float, float] = (-2.0, 50.0)
    y_half_m: float = 8.0
    res_x_m: float = 0.25
    res_y_m: float = 0.05
    # 局部對比（標線比兩側路面亮）：與左右各 side_dist_m 外、寬 side_width_m 的帶狀平均比較
    side_dist_m: float = 0.5
    side_width_m: float = 0.2
    contrast_min: float = 18.0
    # 顏色（OpenCV HSV）
    white_s_max: int = 70
    white_v_min: int = 120
    yellow_h: tuple[int, int] = (12, 40)
    yellow_s_min: int = 60
    yellow_v_min: int = 90
    use_yellow: bool = True
    # 垂直物體造成的放射狀條紋
    remove_radial: bool = True
    radial_tol_deg: float = 6.0
    radial_min_angle_deg: float = 8.0
    radial_min_len_m: float = 2.0
    # 滑動視窗
    n_windows: int = 15
    window_half_m: float = 0.55
    min_pix_window: int = 4
    refine_half_m: float = 0.35  # 第二階段：沿擬合曲線的搜尋帶半寬
    refine_iters: int = 2
    # 車道模型
    lane_width_m: float = 3.5
    lane_width_range: tuple[float, float] = (2.6, 4.8)
    base_search_m: float = 3.2  # 初始搜尋時，左右線距自車中心最多幾公尺
    # 擬合
    min_line_pix: int = 25
    min_support_m: float = 6.0  # 支撐點 x 範圍下限
    quad_min_support_m: float = 18.0  # 支撐範圍小於此值只做一次擬合
    c2_reg: float = 2e3  # 二次項的脊迴歸懲罰（短支撐時避免亂彎）
    x_eval_m: float = 0.0  # 在哪個 x 評估偏移與航向（自車中心）
    # 近處權重：x 超過第一個可見距離後，權重 1 / (1 + ((x − x_vis) / fit_decay_m)²)。
    # 道路常是「直線接圓弧」，單一個二次式擬合不了整段；控制需要的是近處，遠處只當形狀參考。
    fit_decay_m: float = 20.0
    width_update_tol_m: float = 0.6  # 量到的車道寬與設定值差太多就不更新（避免錯配時漂移）
    width_update_min_support_m: float = 15.0
    # 排除區
    hud_rects_norm: list[tuple[float, float, float, float]] = field(default_factory=lambda: [(0.0, 0.70, 0.19, 1.0)])
    extra_polys_norm: list[list[tuple[float, float]]] = field(default_factory=list)
    # 時間
    width_alpha: float = 0.05  # 車道寬 EMA
    max_lost_frames: int = 10  # 連續失敗幾張後丟掉先驗


@dataclass
class LaneLine:
    coef: np.ndarray  # (c0, c1, c2)：y = c0 + c1·x + c2·x²
    n_pix: int
    x_min: float
    x_max: float
    rms_m: float

    def y_at(self, x: np.ndarray | float) -> np.ndarray:
        x = np.asarray(x, dtype=np.float64)
        return self.coef[0] + self.coef[1] * x + self.coef[2] * x * x


@dataclass
class LaneResult:
    valid: bool
    lateral_offset_m: float | None = None
    heading_rad: float | None = None
    curvature: float | None = None
    lane_width_m: float | None = None
    confidence: float = 0.0
    left: LaneLine | None = None
    right: LaneLine | None = None
    center_coef: np.ndarray | None = None
    reason: str = ""
    ms: float = 0.0
    bev_mask: np.ndarray | None = None  # 鳥瞰特徵遮罩（除錯用）

    @property
    def offset_m(self) -> float | None:
        return self.lateral_offset_m

    def path_xy(self, length_m: float = 60.0, n: int = 31) -> np.ndarray | None:
        if self.center_coef is None:
            return None
        x = np.linspace(0.0, length_m, n)
        c = self.center_coef
        return np.stack([x, c[0] + c[1] * x + c[2] * x * x], axis=1)

    def plan_fields(self) -> dict[str, Any]:
        if not self.valid:
            return {}
        return {"lateral_offset_m": self.lateral_offset_m, "debug": {"lane_tuple": (self.lateral_offset_m, self.heading_rad, self.curvature)}}


class LaneDetector:
    """process(bgr) → LaneResult；draw(img, result) 疊圖。相機參數由 CameraModel 提供（預設模擬器追尾鏡頭）。"""

    def __init__(self, cam: CameraModel | None = None, cfg: LaneConfig | None = None, car: EgoCarBox | None = None) -> None:
        self.cfg = cfg or LaneConfig()
        self.cam0 = cam or CameraModel.sim_chase()
        self.car = car if car is not None else EgoCarBox()
        self._key: tuple | None = None
        self.prior: tuple[LaneLine | None, LaneLine | None] = (None, None)
        self.lane_w = self.cfg.lane_width_m
        self.lost = 0

    # ------------------------------------------------------------ 幾何快取
    def _setup(self, w: int, h: int) -> None:
        if self._key == (w, h):
            return
        c = self.cfg
        cam = self.cam0.scaled(w, h)
        self.cam = cam
        self.bev: BEVGrid = cam.bev(c.x_range_m, (-c.y_half_m, c.y_half_m), c.res_x_m, c.res_y_m)
        img_valid = exclusion_mask(cam, self.car, c.hud_rects_norm, c.extra_polys_norm)
        bv = self.bev.valid_mask(img_valid)
        # 外擴一點，避開自車邊緣與畫面邊緣的假邊
        self.bev_valid = cv2.erode(bv, np.ones((3, 5), np.uint8))
        self.xs = self.bev.x_of_row(np.arange(self.bev.rows))
        self.ys = self.bev.y_of_col(np.arange(self.bev.cols))
        self.side_px = max(1, int(round(c.side_dist_m / c.res_y_m)))
        self.side_w = max(1, int(round(c.side_width_m / c.res_y_m)))
        # 自車車道兩側（|y| ≤ 2.5 m）第一個大致可見的 x：追尾鏡頭下約 20 m（更近的被車身擋住）
        center_cols = np.abs(self.ys) <= 2.5
        vis = (self.bev_valid[:, center_cols] > 0).mean(axis=1)
        ok_rows = np.flatnonzero(vis > 0.5)
        self.x_vis = float(self.xs[ok_rows].min()) if len(ok_rows) else float(c.x_range_m[0])
        self.win_edges = np.linspace(c.x_range_m[0], c.x_range_m[1], c.n_windows + 1)
        self.win_mids = 0.5 * (self.win_edges[:-1] + self.win_edges[1:])
        self._key = (w, h)

    # ------------------------------------------------------------ 特徵
    def features(self, bgr: np.ndarray, boxes: list[np.ndarray] | None = None) -> np.ndarray:
        """鳥瞰特徵遮罩（uint8 0/255）：白或黃，且比左右兩側的路面亮（成對邊緣）。"""
        c = self.cfg
        bev = self.bev.warp(bgr)
        hsv = cv2.cvtColor(bev, cv2.COLOR_BGR2HSV)
        gray = hsv[:, :, 2].astype(np.float32)
        side = cv2.blur(gray, (2 * self.side_w + 1, 1))
        d = self.side_px
        left = np.empty_like(side)
        right = np.empty_like(side)
        left[:, d:] = side[:, :-d]
        left[:, :d] = side[:, :1]
        right[:, :-d] = side[:, d:]
        right[:, -d:] = side[:, -1:]
        contrast = np.minimum(gray - left, gray - right)
        s, v = hsv[:, :, 1], hsv[:, :, 2]
        white = (s <= c.white_s_max) & (v >= c.white_v_min)
        m = white
        if c.use_yellow:
            hh = hsv[:, :, 0]
            yellow = (hh >= c.yellow_h[0]) & (hh <= c.yellow_h[1]) & (s >= c.yellow_s_min) & (v >= c.yellow_v_min)
            m = m | yellow
        m = m & (contrast >= c.contrast_min) & (self.bev_valid > 0)
        out = m.astype(np.uint8) * 255
        if c.remove_radial:
            out = self._remove_radial_streaks(out)
        if boxes:
            # 其他車輛（YOLO 框）在鳥瞰圖中會被拉長成假線 → 遮掉
            h, w = bgr.shape[:2]
            bm = np.zeros((h, w), np.uint8)
            for b in boxes:
                x1, y1, x2, y2 = (int(round(v)) for v in b[:4])
                cv2.rectangle(bm, (x1, y1), (x2, y2), 255, -1)
            out[self.bev.warp(bm, interp=cv2.INTER_NEAREST) > 0] = 0
        return out

    def _remove_radial_streaks(self, mask: np.ndarray) -> np.ndarray:
        """垂直的物體（路邊反光柱、路燈、行人）在鳥瞰圖裡會被拉成「從相機地面點放射出去」的長條。
        連通元件的主軸與「相機 → 元件中心」的射線方向幾乎一致、又明顯偏離正前方 → 視為垂直物體，移除。
        自車車道的標線在正前方附近（射線偏角小），不會被這條規則誤刪。"""
        c = self.cfg
        n, lab, st, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
        if n <= 1:
            return mask
        r, cc = np.nonzero(lab)
        lb = lab[r, cc]
        x, y = self.xs[r], self.ys[cc]
        cnt = np.bincount(lb, minlength=n).astype(np.float64)
        cnt[0] = 1.0
        mx = np.bincount(lb, x, n) / cnt
        my = np.bincount(lb, y, n) / cnt
        sxx = np.bincount(lb, x * x, n) / cnt - mx * mx
        syy = np.bincount(lb, y * y, n) / cnt - my * my
        sxy = np.bincount(lb, x * y, n) / cnt - mx * my
        tr = sxx + syy
        det = sxx * syy - sxy * sxy
        disc = np.sqrt(np.maximum(tr * tr / 4 - det, 0.0))
        l1, l2 = tr / 2 + disc, np.maximum(tr / 2 - disc, 1e-6)
        th_c = 0.5 * np.arctan2(2 * sxy, sxx - syy)  # 主軸方向（相對 x 軸）
        th_r = np.arctan2(my, mx - self.cam.C[0])  # 相機 → 元件中心的射線
        length = 4.0 * np.sqrt(np.maximum(l1, 0.0))
        bad = (
            (np.abs(np.sin(th_c - th_r)) < math.sin(math.radians(c.radial_tol_deg)))
            & (np.abs(th_r) > math.radians(c.radial_min_angle_deg))
            & (length > c.radial_min_len_m)
            & (l1 / l2 > 16.0)
        )
        bad[0] = False
        if not bad.any():
            return mask
        out = mask.copy()
        out[bad[lab]] = 0
        return out

    # ------------------------------------------------------------ 擬合
    def _fit(self, x: np.ndarray, y: np.ndarray) -> LaneLine | None:
        c = self.cfg
        if len(x) < c.min_line_pix:
            return None
        x_min, x_max = float(x.min()), float(x.max())
        if x_max - x_min < c.min_support_m:
            return None
        quad = x_max - x_min >= c.quad_min_support_m
        A = np.stack([np.ones_like(x), x, x * x], axis=1)
        if not quad:
            A = A[:, :2]
        # 二次項脊迴歸：在法方程式加上懲罰（以 x 的尺度正規化）
        wx = self._wx(x)
        Aw = A * wx[:, None]
        AtA = Aw.T @ A
        Aty = Aw.T @ y
        if quad:
            AtA[2, 2] += c.c2_reg * float(wx.sum()) / 1e4
        coef = np.linalg.solve(AtA + 1e-9 * np.eye(len(AtA)), Aty)
        if not quad:
            coef = np.array([coef[0], coef[1], 0.0])
        rms = float(np.sqrt(np.average((y - (coef[0] + coef[1] * x + coef[2] * x * x)) ** 2, weights=wx)))
        return LaneLine(coef, int(len(x)), x_min, x_max, rms)

    def _wx(self, x: np.ndarray) -> np.ndarray:
        """近處權重（第一個可見距離以內為 1）。"""
        d = np.maximum(np.asarray(x, dtype=np.float64) - self.x_vis, 0.0) / self.cfg.fit_decay_m
        return 1.0 / (1.0 + d * d)

    def _joint(self, px: np.ndarray, py: np.ndarray, L: LaneLine, R: LaneLine) -> tuple[LaneLine | None, LaneLine | None]:
        """左右線平行的車道模型：各自的截距、共用的斜率與二次項。虛線那一側借實線的形狀。
        某一側的殘差明顯過大 → 只回傳另一側。"""
        c = self.cfg
        curL, curR = L, R
        for half in (0.5, c.refine_half_m):
            dl = np.abs(py - curL.y_at(px))
            dr = np.abs(py - curR.y_at(px))
            sl = (dl <= half) & (dl < dr)
            sr = (dr <= half) & (dr <= dl)
            nl, nr = int(np.count_nonzero(sl)), int(np.count_nonzero(sr))
            if nl < c.min_line_pix // 2 or nr < c.min_line_pix // 2:
                return (curL, None) if nl >= nr else (None, curR)
            x = np.concatenate([px[sl], px[sr]])
            y = np.concatenate([py[sl], py[sr]])
            isl = np.concatenate([np.ones(nl), np.zeros(nr)])
            # 每條線總權重相當（像素多的實線不會完全主導，但仍提供形狀）
            wts = np.concatenate([np.full(nl, 1.0 / math.sqrt(nl)), np.full(nr, 1.0 / math.sqrt(nr))]) * np.sqrt(self._wx(x))
            quad = float(x.max() - x.min()) >= c.quad_min_support_m
            cols = [isl, 1.0 - isl, x] + ([x * x] if quad else [])
            A = np.stack(cols, axis=1)
            Aw = A * wts[:, None]
            AtA = Aw.T @ Aw + 1e-9 * np.eye(A.shape[1])
            sol = np.linalg.solve(AtA, Aw.T @ (y * wts))
            c2 = float(sol[3]) if quad else 0.0
            cl, cr, c1 = float(sol[0]), float(sol[1]), float(sol[2])
            res = y - (np.where(isl > 0, cl, cr) + c1 * x + c2 * x * x)
            wxl, wxr = self._wx(x[:nl]), self._wx(x[nl:])
            rl = float(np.sqrt(np.average(res[:nl] ** 2, weights=wxl)))
            rr = float(np.sqrt(np.average(res[nl:] ** 2, weights=wxr)))
            xl, xr = px[sl], px[sr]
            curL = LaneLine(np.array([cl, c1, c2]), nl, float(xl.min()), float(xl.max()), rl)
            curR = LaneLine(np.array([cr, c1, c2]), nr, float(xr.min()), float(xr.max()), rr)
        if curL.rms_m > 0.25 and curL.rms_m > 2.5 * curR.rms_m:
            return None, R
        if curR.rms_m > 0.25 and curR.rms_m > 2.5 * curL.rms_m:
            return L, None
        return curL, curR

    def _sibling(self, px: np.ndarray, py: np.ndarray, ln: LaneLine, delta: float) -> LaneLine | None:
        """平行車道假設：沿用 ln 的形狀（斜率、二次項），在 ln + delta 附近找另一條線，只估截距。
        虛線像素少、滑動視窗容易走偏，借實線的形狀就穩定得多。"""
        c = self.cfg
        shape = ln.coef[1] * px + ln.coef[2] * px * px
        sel = np.abs(py - (ln.coef[0] + delta + shape)) <= 0.6
        if np.count_nonzero(sel) < c.min_line_pix // 2:
            return None
        icpt = float(np.median(py[sel] - shape[sel]))
        sel = np.abs(py - (icpt + shape)) <= c.refine_half_m
        n = int(np.count_nonzero(sel))
        if n < c.min_line_pix // 2:
            return None
        xs = px[sel]
        if float(xs.max() - xs.min()) < c.min_support_m:
            return None
        icpt = float(np.mean(py[sel] - shape[sel]))
        rms = float(np.sqrt(np.mean((py[sel] - shape[sel] - icpt) ** 2)))
        return LaneLine(np.array([icpt, ln.coef[1], ln.coef[2]]), n, float(xs.min()), float(xs.max()), rms)

    def _initialize(self, px: np.ndarray, py: np.ndarray) -> tuple[LaneLine | None, LaneLine | None]:
        starts, x0 = self._base_candidates(px, py)
        cands: list[LaneLine] = []
        for y0 in starts:
            sel = self._sliding(py, y0, x0)
            ln = self._fit(px[sel], py[sel]) if len(sel) else None
            ln = self._refine(px, py, ln) if ln is not None else None
            if ln is not None:
                cands.append(ln)
        # 最可信的兩條線各往左右平移一個車道寬，找平行的另一條（虛線）
        ranked = sorted(cands, key=lambda ln: -(ln.n_pix * (ln.x_max - ln.x_min)) / (1.0 + 10.0 * ln.rms_m))
        for ln in ranked[:2]:
            for delta in (self.lane_w, -self.lane_w):
                sib = self._sibling(px, py, ln, delta)
                if sib is not None:
                    cands.append(sib)
        return self._select_pair(cands)

    def _plausible(self, left: LaneLine | None, right: LaneLine | None) -> tuple[LaneLine | None, LaneLine | None]:
        """自車車道的左右線：位置（左線在 0.15..base_search_m、右線對稱）、寬度、平行度都要合理。"""
        c = self.cfg
        x0 = c.x_eval_m
        if left is not None and not (0.15 < float(left.y_at(x0)) < c.base_search_m):
            left = None
        if right is not None and not (-c.base_search_m < float(right.y_at(x0)) < -0.15):
            right = None
        if left is not None and right is not None:
            wd = float(left.y_at(x0) - right.y_at(x0))
            par = abs(math.atan(left.coef[1]) - math.atan(right.coef[1]))
            if not (c.lane_width_range[0] <= wd <= c.lane_width_range[1]) or par > 0.15:
                if left.n_pix / (1 + 10 * left.rms_m) >= right.n_pix / (1 + 10 * right.rms_m):
                    right = None
                else:
                    left = None
        return left, right

    def _pixels(self, mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        r, cc = np.nonzero(mask)
        return self.xs[r], self.ys[cc]

    def _walk(self, py: np.ndarray, order: range, yc: float, slope: float, last_x: float | None,
              keep: list[np.ndarray]) -> tuple[float, float, float | None]:
        """沿 order 的視窗逐一找像素；找不到就沿斜率外插。回傳最後的（y, 斜率, x）。"""
        c = self.cfg
        mids = self.win_mids
        for i in order:
            xm = mids[i]
            yc_pred = yc + slope * (xm - last_x) if last_x is not None else yc
            idx = self._bin_index[i]
            sel = idx[np.abs(py[idx] - yc_pred) <= c.window_half_m] if len(idx) else idx
            if len(sel) >= c.min_pix_window:
                y_new = float(np.mean(py[sel]))
                if last_x is not None and abs(xm - last_x) > 1e-6:
                    s_new = float(np.clip((y_new - yc) / (xm - last_x), -0.6, 0.6))
                    slope = s_new if slope == 0.0 else 0.5 * slope + 0.5 * s_new
                yc, last_x = y_new, xm
                keep.append(sel)
            else:
                yc = yc_pred
                if last_x is not None:
                    last_x = xm
        return yc, slope, last_x

    def _sliding(self, py: np.ndarray, y0: float, x0: float) -> np.ndarray:
        """滑動視窗：從 x0 所在的視窗（y≈y0）先往前走到最遠，再從起點往後走到最近
        （往後走沿用往前學到的斜率）。沒有像素的視窗沿斜率外插（車身遮擋、虛線間隔）。回傳像素索引。"""
        n = self.cfg.n_windows
        i0 = int(np.clip(np.searchsorted(self.win_edges, x0) - 1, 0, n - 1))
        keep: list[np.ndarray] = []
        y_i0, s_i0, x_i0 = self._walk(py, range(i0, i0 + 1), y0, 0.0, None, keep)
        _, slope, _ = self._walk(py, range(i0 + 1, n), y_i0, s_i0, x_i0, keep)
        self._walk(py, range(i0 - 1, -1, -1), y_i0, slope, x_i0 if x_i0 is not None else self.win_mids[i0], keep)
        return np.concatenate(keep) if keep else np.zeros(0, np.int64)

    def _refine(self, px: np.ndarray, py: np.ndarray, line: LaneLine) -> LaneLine | None:
        c = self.cfg
        cur: LaneLine | None = line
        for _ in range(c.refine_iters):
            if cur is None:
                return None
            sel = np.abs(py - cur.y_at(px)) <= c.refine_half_m
            cur = self._fit(px[sel], py[sel])
        return cur

    def _base_candidates(self, px: np.ndarray, py: np.ndarray) -> tuple[list[float], float]:
        """第一個可見帶（x_vis 起 15 m）的橫向直方圖峰值 → 候選線的起始 y；回傳（候選, 帶的中心 x）。"""
        c = self.cfg
        xa = self.x_vis
        band = (px >= xa) & (px <= xa + 15.0)
        if np.count_nonzero(band) < c.min_pix_window:
            band = np.ones(len(px), bool)
        bins = np.arange(-c.y_half_m, c.y_half_m + 0.1, 0.1)
        hist, _ = np.histogram(py[band], bins=bins)
        hist = np.convolve(hist.astype(np.float64), np.ones(5) / 5.0, mode="same")
        centers = 0.5 * (bins[:-1] + bins[1:])
        peaks = []
        thr = max(1.0, 0.12 * float(hist.max()) if len(hist) else 1.0)
        for i in range(1, len(hist) - 1):
            if hist[i] >= thr and hist[i] >= hist[i - 1] and hist[i] > hist[i + 1]:
                peaks.append((float(hist[i]), float(centers[i])))
        peaks.sort(reverse=True)
        out: list[float] = []
        for _, y in peaks:
            if all(abs(y - o) > 0.8 for o in out):
                out.append(y)
        return out[:6], xa + 7.5

    def _select_pair(self, cands: list[LaneLine]) -> tuple[LaneLine | None, LaneLine | None]:
        """從所有候選線（各自外插到 x_eval）挑出自車所在車道的左右線。"""
        c = self.cfg
        x0 = c.x_eval_m
        lefts = [ln for ln in cands if 0.15 < ln.y_at(x0) < c.base_search_m]
        rights = [ln for ln in cands if -c.base_search_m < ln.y_at(x0) < -0.15]
        best, best_cost = (None, None), 1e9
        for L in lefts:
            for R in rights:
                wd = float(L.y_at(x0) - R.y_at(x0))
                if not (c.lane_width_range[0] <= wd <= c.lane_width_range[1]):
                    continue
                par = abs(math.atan(L.coef[1]) - math.atan(R.coef[1]))
                if par > 0.12:
                    continue
                cost = abs(0.5 * float(L.y_at(x0) + R.y_at(x0))) + 0.5 * abs(wd - self.lane_w) + 3.0 * par
                if cost < best_cost:
                    best, best_cost = (L, R), cost
        if best[0] is not None:
            return best
        L = min(lefts, key=lambda ln: float(ln.y_at(x0)), default=None)
        R = max(rights, key=lambda ln: float(ln.y_at(x0)), default=None)
        # 只留比較可信的一條（另一條由車道寬推出）
        if L is not None and R is not None:
            if L.n_pix / (1 + 10 * L.rms_m) >= R.n_pix / (1 + 10 * R.rms_m):
                R = None
            else:
                L = None
        return L, R

    # ------------------------------------------------------------ 主流程
    def reset(self) -> None:
        self.prior = (None, None)
        self.lane_w = self.cfg.lane_width_m
        self.lost = 0

    def process(self, bgr: np.ndarray, boxes: list[np.ndarray] | None = None) -> LaneResult:
        t0 = time.perf_counter()
        c = self.cfg
        h, w = bgr.shape[:2]
        self._setup(w, h)
        mask = self.features(bgr, boxes)
        px, py = self._pixels(mask)
        res = LaneResult(False, bev_mask=mask)

        # 像素依視窗分箱（滑動視窗只看自己那一箱）
        bins = np.clip(np.searchsorted(self.win_edges, px) - 1, 0, c.n_windows - 1)
        order = np.argsort(bins, kind="stable")
        counts = np.bincount(bins, minlength=c.n_windows)
        splits = np.cumsum(counts)[:-1]
        self._bin_index = np.split(order, splits)

        pl, pr = self.prior
        left: LaneLine | None = None
        right: LaneLine | None = None
        if pl is not None or pr is not None:
            # 追蹤模式：沿上一張的曲線搜尋
            left = self._refine(px, py, pl) if pl is not None else None
            right = self._refine(px, py, pr) if pr is not None else None
            if left is not None and right is not None:
                left, right = self._joint(px, py, left, right)
            left, right = self._plausible(left, right)
        if left is None or right is None:
            # 初始化（或追蹤只剩一條線時重找）：第一個可見帶的每個峰值各跑一次滑動視窗，
            # 擬合後外插到自車位置再挑左右線
            il, ir = self._initialize(px, py)
            if il is not None and ir is not None:
                il, ir = self._joint(px, py, il, ir)
            il, ir = self._plausible(il, ir)
            if (il is not None and ir is not None) or (left is None and right is None):
                left, right = il, ir

        if left is None and right is None:
            self.lost += 1
            if self.lost > c.max_lost_frames:
                self.reset()
            else:
                self.prior = (None, None) if self.lost > 2 else self.prior
            res.reason = "no_lines"
            res.ms = (time.perf_counter() - t0) * 1e3
            return res
        self.lost = 0
        if left is not None and right is not None:
            center = 0.5 * (left.coef + right.coef)
            wd = float(left.y_at(c.x_eval_m) - right.y_at(c.x_eval_m))
            sup = min(left.x_max - left.x_min, right.x_max - right.x_min)
            if abs(wd - c.lane_width_m) <= c.width_update_tol_m and sup >= c.width_update_min_support_m:
                self.lane_w = (1 - c.width_alpha) * self.lane_w + c.width_alpha * wd
        elif left is not None:
            center = left.coef - np.array([0.5 * self.lane_w, 0.0, 0.0])
        else:
            center = right.coef + np.array([0.5 * self.lane_w, 0.0, 0.0])
        x0 = c.x_eval_m
        c0, c1, c2 = center
        y0 = c0 + c1 * x0 + c2 * x0 * x0
        dy = c1 + 2 * c2 * x0
        res.lateral_offset_m = float(y0)
        res.heading_rad = float(math.atan(dy))
        res.curvature = float(2 * c2 / (1 + dy * dy) ** 1.5)
        res.lane_width_m = float(self.lane_w)
        res.left, res.right, res.center_coef = left, right, center
        res.confidence = self._confidence(left, right)
        res.valid = res.confidence > 0.05
        # 下一張的先驗：只沿用找到的線；只找到一條時另一條由車道寬推出
        if left is not None and right is None:
            right_p = LaneLine(left.coef - np.array([self.lane_w, 0, 0]), 0, left.x_min, left.x_max, 1.0)
            self.prior = (left, right_p)
        elif right is not None and left is None:
            left_p = LaneLine(right.coef + np.array([self.lane_w, 0, 0]), 0, right.x_min, right.x_max, 1.0)
            self.prior = (left_p, right)
        else:
            self.prior = (left, right)
        res.ms = (time.perf_counter() - t0) * 1e3
        return res

    def _confidence(self, left: LaneLine | None, right: LaneLine | None) -> float:
        c = self.cfg
        span = c.x_range_m[1] - c.x_range_m[0]

        def q(ln: LaneLine | None) -> float:
            if ln is None:
                return 0.0
            sup = min(1.0, (ln.x_max - ln.x_min) / (0.6 * span))
            npx = min(1.0, ln.n_pix / 150.0)
            fit = math.exp(-ln.rms_m / 0.15)
            return sup * (0.5 + 0.5 * npx) * fit

        ql, qr = q(left), q(right)
        if left is not None and right is not None:
            par = math.exp(-abs(math.atan(left.coef[1]) - math.atan(right.coef[1])) / 0.08)
            return float(0.5 * (ql + qr) * (0.6 + 0.4 * par))
        return float(0.6 * max(ql, qr))

    # ------------------------------------------------------------ 疊圖
    def draw(self, img: np.ndarray, res: LaneResult) -> np.ndarray:
        if self._key is None:
            return img
        h, w = img.shape[:2]
        cam = self.cam if (w, h) == (self.cam.width, self.cam.height) else self.cam0.scaled(w, h)
        xs = np.linspace(max(self.cfg.x_range_m[0], 0.0), self.cfg.x_range_m[1], 40)
        for ln, col in ((res.left, (255, 255, 0)), (res.right, (255, 255, 0))):
            if ln is None:
                continue
            uv, ok = cam.ground_to_image(np.stack([xs, ln.y_at(xs)], axis=1))
            pts = np.round(uv[ok]).astype(np.int32).reshape(-1, 1, 2)
            if len(pts) >= 2:
                cv2.polylines(img, [pts], False, col, 2, cv2.LINE_AA)
        if res.center_coef is not None:
            cc = res.center_coef
            uv, ok = cam.ground_to_image(np.stack([xs, cc[0] + cc[1] * xs + cc[2] * xs * xs], axis=1))
            pts = np.round(uv[ok]).astype(np.int32).reshape(-1, 1, 2)
            if len(pts) >= 2:
                cv2.polylines(img, [pts], False, (0, 200, 0), 1, cv2.LINE_AA)
        if res.valid:
            txt = (
                f"lane off={res.lateral_offset_m:+.2f}m hdg={math.degrees(res.heading_rad or 0):+.1f}deg "
                f"k={res.curvature * 1e3:+.1f}e-3 w={res.lane_width_m:.2f} c{res.confidence:.2f}"
            )
        else:
            txt = f"lane -- {res.reason}"
        org = (int(0.2 * w), h - 34)  # 小地圖（左下）右邊
        cv2.putText(img, txt, org, cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(img, txt, org, cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1, cv2.LINE_AA)
        return img
