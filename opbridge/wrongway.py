#!/usr/bin/env python3
"""逆向（開到對向車道）偵測：美國／Leonida 的道路，黃線一定在車子左邊（雙黃線分隔對向、分隔道路的左側路緣線）。
黃線出現在車子右邊 = 開在對向車道（或逆向進了單向道路）。

2026-11-20：openpilot 在車道合併處看不到車道線（機率 < 0.1），沿端到端路徑越過雙黃線、開上對向的單線橋；
對向車全部堵在面前、AEB 一停一走，NPC 下車把主角拖出車外打死。模型自己不知道「靠右」這件事，要另外看。

偵測（追尾鏡頭畫面，960×540 處理）：
- Lab 的 b*（黃–藍軸）做水平 top-hat：只留下「比左右鄰近明顯更黃、寬度 < 17 px」的細結構 = 路面上的黃色標線。
  陽光下的柏油、枯草雖然偏黃，但是一大片，top-hat 後就沒了；白線 b* ≈ 128，不會進來。
- 連通區塊：太短（< 40 px）或太胖的丟掉（花叢、自車貼紙、黑黃警示柱）；自車框內的丟掉。
- 每個區塊的像素投影到地面（追尾鏡頭針孔模型），轉到車身座標（小地圖箭頭角 = 車頭相對鏡頭），
  取車前 2–20 m 的點擬合直線 → 在車頭前方 6 m 處的橫向位置（左正）與方向。方向要大致跟車頭平行（< 25°）。
判斷：右邊（< −0.5 m）有黃線、左邊沒有，連續 hold_s 秒 → 逆向。左邊看到黃線（或沒有黃線）clear_s 秒 → 解除。
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np


@dataclass
class WrongWayConfig:
    scale: float = 0.5  # 處理解析度 = 來源 × scale
    tophat_px: int = 17  # 比這個窄的黃色結構才算標線（960 寬）
    th_min: int = 10  # top-hat 後的 b* 至少高出鄰近這麼多
    b_min: int = 145  # b* 本身至少這麼黃（128 = 中性）
    min_len_px: float = 40.0  # 區塊外接框對角線至少這麼長（960 寬）
    max_fill: float = 0.45  # 區塊像素 / 外接框面積：線是斜的細長條 → 很小；一團花、貼紙 → 大
    # 擬合用的點（m，相對車身中心）：含車身旁邊與後方 —— 彎道上車前的線常被自己的車擋住、逆光看不到，
    # 車旁那段反而最清楚（2026-11-20 第十一輪：只看車前時晚了 50 s 才判定，期間正面撞上對向的廂型車）
    x_range: tuple[float, float] = (-6.0, 20.0)
    x_eval: float = 6.0  # 在這個距離量橫向位置
    max_angle_deg: float = 25.0  # 黃線方向要大致跟車頭平行
    side_m: float = 0.5  # |橫向| 超過這個才算在左／右
    # 太遠的不算（路邊別的路、樹叢）：逆向時的中線在右邊 1.3–4.7 m（2026-11-20 錄影）；樹林裡畫面邊緣的草叢 7.4 m、
    # 平板拖車車斗的條紋 6.2 m
    max_side_m: float = 6.0
    min_pts: int = 25
    min_extent_m: float = 4.0  # 地面上至少這麼長（2026-11-20：樹林、草叢裡被陽光照亮的葉子一團團，有些細長但都短）
    max_resid_m: float = 0.25  # 擬合直線的橫向殘差 RMS：標線是直的，草叢不規則
    # 豎著的東西（樹幹、枝條、桿子）投影到地面 = 從相機正下方往外放射的直線：在相機座標裡擬合的直線
    # 通過相機正下方這麼近以內 → 不是地面標線（2026-11-20 樹林裡被照亮的細樹幹被當成右邊的黃線）
    min_cam_offset_m: float = 0.7  # 樹幹約 0 ± 0.4；貼著車子的車道線約 1.0–1.5（擬合有雜訊）
    # 場景色偏：被照亮的路面中位 b* ≥ tint_b 或 a* ≥ tint_a（鈉燈的橘光、夕陽）→ 整個畫面都偏黃，白色護欄、白線也像黃線
    # → 不判斷（2026-11-20 夜裡橋上：鈉燈下的白色護欄被當成右邊的黃線，救援往右打滿、朝護欄開過去）。
    # 量到的：鈉燈 b* 153–159／a* 139–141；白天真的逆向 b* 132–147／a* 129–134
    tint_b: float = 150.0
    tint_a: float = 137.0
    # 被自己的車擋成兩段的黃線（車旁那段落在自車框裡、車後那段很短）：橫向位置、角度都對得上的線段合併起來再判斷長度。
    # 自車框裡的線段一定要跟框外的線段同一組才算（自己車身上的黃色貼紙、條紋不能單獨成立）
    # （2026-11-21 使用者的輔助駕駛：雙黃線在車右側 1.6 m，框裡那段 4.2 m 被遮掉、車後那段 1.9 m 太短 → 逆向沒偵測到）
    merge_dy_m: float = 0.4
    merge_dang_deg: float = 8.0
    seg_min_pts: int = 15
    seg_min_extent_m: float = 1.0
    hold_s: float = 1.2
    clear_s: float = 2.0  # 左邊看到黃線這麼久 → 解除
    clear_none_s: float = 8.0  # 完全沒看到黃線這麼久也解除（彎道上、逆光時黃線常常斷掉，不能一看不到就當作回到右邊）


@dataclass
class YellowLine:
    y_m: float  # 車頭前方 x_eval 處的橫向位置（左正）
    angle_deg: float  # 相對車頭（左正）
    n: int
    extent_m: float = 0.0  # 沿車頭方向的長度
    resid_m: float = 0.0  # 擬合直線的橫向殘差 RMS

    @property
    def strong(self) -> bool:
        """很明確的標線：長、點多、很直。openpilot 看不到車道（夜裡、路口）時也可以相信它。"""
        return self.extent_m >= 6.0 and self.n >= 150 and self.resid_m <= 0.12


def yellow_mask(small_bgr: np.ndarray, cfg: WrongWayConfig) -> np.ndarray:
    import cv2

    lab = cv2.cvtColor(small_bgr, cv2.COLOR_BGR2LAB)
    b = lab[..., 2]
    k = cv2.getStructuringElement(cv2.MORPH_RECT, (cfg.tophat_px, 1))
    th = cv2.morphologyEx(b, cv2.MORPH_TOPHAT, k)
    return ((th >= cfg.th_min) & (b >= cfg.b_min)).astype(np.uint8)


def scene_tint(bgr: np.ndarray) -> tuple[float, float] | None:
    """畫面下半中間（路面）被照亮部分的中位 (b*, a*)；太暗 → None。"""
    import cv2

    small = cv2.resize(bgr, (480, 270), interpolation=cv2.INTER_AREA)
    lab = cv2.cvtColor(small[150:260, 60:420], cv2.COLOR_BGR2LAB)
    lit = lab[..., 0] > 60
    if int(lit.sum()) < 100:
        return None
    return float(np.median(lab[..., 2][lit])), float(np.median(lab[..., 1][lit]))


def _ground(u: np.ndarray, v: np.ndarray, w: int, h: int, hfov_deg: float, cam_h: float, pitch_deg: float):
    """來源像素（全解析度座標）→ 地面點（相機正下方為原點，X 前、Y 左）；地平線以上的點 → nan。"""
    f = 0.5 * w / math.tan(math.radians(hfov_deg) / 2)
    p = math.radians(pitch_deg)
    s_, c_ = math.sin(p), math.cos(p)
    xr = (u - 0.5 * w) / f
    yr = (v - 0.5 * h) / f
    # 相機座標（右、下、前）→ 道路座標（前、左、上）：見 frames._cam_axes 的轉置
    dx = -s_ * yr + c_
    dy = -xr
    dz = -c_ * yr - s_
    ok = dz < -1e-3
    t = np.where(ok, cam_h / np.where(ok, -dz, 1.0), np.nan)
    return t * dx, t * dy


def yellow_lines(bgr: np.ndarray, hfov_deg: float, cam_h: float, cam_x: float, pitch_deg: float,
                 ego_rect: tuple[float, float, float, float] | None, arrow_deg: float | None,
                 cfg: WrongWayConfig | None = None, exclude=()) -> list[YellowLine]:
    """追尾鏡頭畫面上的黃色標線（車身座標）。ego_rect：自車框（正規化 x0, y0, x1, y1）；arrow_deg：車頭相對鏡頭（右正）；
    exclude：其他車輛／行人的框（正規化）—— 車身上的橘黃條紋（平板拖車的車斗側邊）不是標線。"""
    import cv2

    cfg = cfg or WrongWayConfig()
    tint = scene_tint(bgr)
    if tint is not None and (tint[0] >= cfg.tint_b or tint[1] >= cfg.tint_a):
        return []  # 照明本身就偏黃／偏橘：分不出黃線
    H, W = bgr.shape[:2]
    sw, sh = int(W * cfg.scale), int(H * cfg.scale)
    small = cv2.resize(bgr, (sw, sh), interpolation=cv2.INTER_AREA)
    m = yellow_mask(small, cfg)
    # 地平線以上不看（俯角 p：地平線在中心上方 f·tan p）
    f_s = 0.5 * sw / math.tan(math.radians(hfov_deg) / 2)
    hz = int(0.5 * sh - f_s * math.tan(math.radians(pitch_deg))) + 4
    m[: max(0, hz)] = 0
    m[int(sh * 0.80):, : int(sw * 0.20)] = 0  # 左下角的小地圖
    for box in list(exclude):
        x0, y0, x1, y1 = box
        m[max(0, int(y0 * sh)):int(y1 * sh) + 1, max(0, int(x0 * sw)):int(x1 * sw) + 1] = 0
    # 自車框：框外、框裡分開找連通塊（框裡的不能單獨成立，見 merge_* 的說明）
    inside = np.zeros_like(m)
    if ego_rect is not None:
        x0, y0, x1, y1 = ego_rect
        ys0, ys1 = max(0, int(y0 * sh)), int(y1 * sh) + 1
        xs0, xs1 = max(0, int(x0 * sw)), int(x1 * sw) + 1
        inside[ys0:ys1, xs0:xs1] = m[ys0:ys1, xs0:xs1]
        m[ys0:ys1, xs0:xs1] = 0
    h_rad = -math.radians(arrow_deg or 0.0)  # 車頭方向（左正）在鏡頭座標
    ch, sh_ = math.cos(h_rad), math.sin(h_rad)
    D = -cam_x  # 車身中心在相機前方幾公尺
    segs: list[dict] = []
    for mask, in_ego in ((m, False), (inside, True)):
        n, lab, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
        for i in range(1, n):
            x, y, w, hh, area = stats[i]
            if math.hypot(w, hh) < (0.5 * cfg.min_len_px if in_ego else cfg.min_len_px) or area > cfg.max_fill * w * hh:
                continue
            ys, xs = np.nonzero(lab[y:y + hh, x:x + w] == i)
            u = (xs + x + 0.5) / cfg.scale
            v = (ys + y + 0.5) / cfg.scale
            X, Y = _ground(u, v, W, H, hfov_deg, cam_h, pitch_deg)
            ok = np.isfinite(X)
            X, Y = X[ok], Y[ok]
            if len(X) >= cfg.min_pts and np.ptp(X) > 1.0:
                kc_, bc_ = np.polyfit(X, Y, 1)  # 相機座標（相機正下方為原點）
                if abs(bc_) < cfg.min_cam_offset_m:
                    continue  # 往相機正下方放射：豎著的東西
            X = X - D
            xc = ch * X + sh_ * Y  # 轉到車身座標
            yc = -sh_ * X + ch * Y
            sel = (xc >= cfg.x_range[0]) & (xc <= cfg.x_range[1]) & (np.abs(yc) <= cfg.max_side_m + 3)
            if sel.sum() < cfg.seg_min_pts:
                continue
            xs_, ys_ = xc[sel], yc[sel]
            if xs_.max() - xs_.min() < cfg.seg_min_extent_m:
                continue
            k, b0 = np.polyfit(xs_, ys_, 1)
            if float(np.sqrt(np.mean((ys_ - (k * xs_ + b0)) ** 2))) > cfg.max_resid_m:
                continue  # 不是一條直線（草叢、樹葉）
            ang = math.degrees(math.atan(k))
            if abs(ang) > cfg.max_angle_deg:
                continue
            segs.append({"x": xs_, "y": ys_, "y_e": float(k * cfg.x_eval + b0), "ang": ang, "in_ego": in_ego})
    # 同一條線（橫向位置、角度都對得上）的線段合併
    groups: list[list[dict]] = []
    for sg in sorted(segs, key=lambda q: -len(q["x"])):
        for g in groups:
            if abs(g[0]["y_e"] - sg["y_e"]) < cfg.merge_dy_m and abs(g[0]["ang"] - sg["ang"]) < cfg.merge_dang_deg:
                g.append(sg)
                break
        else:
            groups.append([sg])
    out: list[YellowLine] = []
    for g in groups:
        if all(q["in_ego"] for q in g):
            continue  # 只有自車框裡的：可能是自己車身上的黃色
        xs_ = np.concatenate([q["x"] for q in g])
        ys_ = np.concatenate([q["y"] for q in g])
        if len(xs_) < cfg.min_pts:
            continue
        ext = float(xs_.max() - xs_.min())
        if ext < cfg.min_extent_m:  # 太短（橫向的停止線、斑馬線一小段、草叢）
            continue
        k, b0 = np.polyfit(xs_, ys_, 1)
        resid = float(np.sqrt(np.mean((ys_ - (k * xs_ + b0)) ** 2)))
        if resid > cfg.max_resid_m:
            continue
        ang = math.degrees(math.atan(k))
        if abs(ang) > cfg.max_angle_deg:
            continue
        yv = float(k * cfg.x_eval + b0)
        if abs(yv) > cfg.max_side_m:
            continue
        out.append(YellowLine(yv, ang, len(xs_), ext, resid))
    return out


@dataclass
class WrongWay:
    cfg: WrongWayConfig = field(default_factory=WrongWayConfig)
    active: bool = False
    since: float | None = None  # 右邊有黃線（左邊沒有）從什麼時候開始
    ok_since: float | None = None
    ok_kind: str = ""  # ok_since 開始時是 left/both 還是 none（解除要的時間不同）
    last: str = "none"  # left／right／both／on／none（這一張）

    def update(self, now: float, lines: list[YellowLine]) -> bool:
        c = self.cfg
        left = any(ln.y_m > c.side_m for ln in lines)
        right = any(ln.y_m < -c.side_m for ln in lines)
        on = any(abs(ln.y_m) <= c.side_m for ln in lines)
        self.last = "both" if (left and right) else "left" if left else "right" if right else "on" if on else "none"
        if right and not left:
            if self.since is None:
                self.since = now
            self.ok_since = None
            if not self.active and now - self.since >= c.hold_s:
                self.active = True
        else:
            self.since = None
            if self.last in ("left", "none", "both"):
                if self.ok_since is None or self.last != self.ok_kind:
                    self.ok_since, self.ok_kind = now, self.last
                need = c.clear_none_s if self.last == "none" else c.clear_s
                if self.active and now - self.ok_since >= need:
                    self.active = False
        return self.active


def left_line_is_yellow(lines: list[YellowLine], max_m: float = 5.0) -> bool:
    """左邊緊鄰的就是黃線（雙黃線／分隔道路左緣）→ 左邊不是同向車道：不准往左換車道。"""
    return any(0.3 < ln.y_m < max_m for ln in lines)


def recovery_path(lines: list[YellowLine], offset_m: float = 1.9, x_eval: float = 6.0,
                  x_max: float = 25.0) -> np.ndarray | None:
    """逆向時開回正確車道的路徑（車身座標 x 前、y 左）：離車子最近的那條黃線（中線）往右平移半個車道。
    越線途中黃線會從右邊移到車底、再到左邊，路徑跟著更新，最後停在黃線右邊 offset_m。"""
    if not lines:
        return None
    ln = min(lines, key=lambda q: abs(q.y_m))
    k = math.tan(math.radians(ln.angle_deg))
    xs = np.arange(1.0, x_max + 0.01, 1.0)
    ys = ln.y_m + k * (xs - x_eval) - offset_m
    return np.vstack([[[0.0, 0.0]], np.stack([xs, ys], axis=1)])
