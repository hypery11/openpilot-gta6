#!/usr/bin/env python3
"""導航轉彎：遊戲 GPS 的轉彎指示 → 減速接近 → 小地圖確認轉角就在前面 → 轉接層循導航線過彎 → 交回 openpilot。

openpilot 不會在路口自己轉彎。試過「打方向燈給 openpilot 轉彎意圖（FrogPilot 的 turn desires）」：
- 模型一拿到意圖就轉，不知道路口在哪裡。2026-11-20 夜間實測：GTA 顯示 21 m 時就左轉，越過雙黃線開上人行道撞到牆。
- 在其他路口又幾乎不轉（曲率 +0.005）。
所以路口轉彎是「駕駛」的工作（真車上也是駕駛自己轉、openpilot 解除）：轉接層循小地圖導航線開過路口，
看得到車道再交回。

  idle →（指示 ≤ approach_m）approach：openpilot 照常保持車道，巡航降到 turn_kph
       →（GPS 距離 ≤ start_m 且小地圖導航線上看得到往指示方向的轉角）manual：openpilot 解除、循線過彎
       →（車頭轉了 ≥ manual_done_turned、前方路線已對正）openpilot 看得到車道 → cooldown，看不到 → exit（繼續循線）
指示消失太久、或沒接合 → idle。

什麼時候開始轉看 GTA 的距離數字（OCR）：小地圖導航時會自動縮放（接近路口時轉角在螢幕上幾乎不動，
2026-11-20 錄影：GPS 42 → 26 m 轉角都在箭頭上方約 100 px），小地圖換算的遠距離不準；GPS ≤ 12 m 時兩者才一致。
小地圖只確認「那個方向真的有轉角」：OCR 偶爾讀錯（124 讀成 1）時不會提早轉。
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass

import numpy as np


# 低速（循線 1.5–6 m/s）搖桿 → 轉向效果比例（κ / k_full）。2026-11-20 實測（4 趟、搖桿 → 0.7 s 後的車身曲率）：
# 車身偏航率 = camodo（虛擬相機已依小地圖箭頭轉到車頭方向）− 沒被補償的箭頭角（arrow − vyaw）的變化率。
# 搖桿 0.17 → κ 0.025、0.32 → 0.045、0.5 → 0.076、0.7 → 0.107、0.9 → 0.121，幾乎線性（循線時搖桿一直在變，
# 這些值被暫態拉低；只取穩定段的樣本太少太散）→ 取 1.15 倍、滿舵 0.14（迴轉半徑約 7 m）。
# 不能用車道維持的 steer_curve（> 8 m/s 量的、中段偏弱）：舊的循線拿它反查，中段實際轉向是想要的 1.3–1.5 倍
# → 延遲 0.7 s 下每 2.7 s 打滿來回、越過雙黃線（2026-11-20 橋上逆向那次）。
LOW_SPEED_CURVE: tuple = ((0.0, 0.0), (0.2, 0.25), (0.4, 0.49), (0.6, 0.75), (0.75, 0.93), (1.0, 1.0))


def curve_effect(pts, u: float) -> float:
    """搖桿量（帶正負號）→ 轉向效果比例（線性內插）。"""
    a = np.array([p[0] for p in pts], float)
    b = np.maximum.accumulate(np.array([p[1] for p in pts], float))
    return math.copysign(float(np.interp(abs(u), a, b)), u)


def curve_inverse(pts, effect: float) -> float:
    """轉向效果比例 → 搖桿量（帶正負號）；死區（效果 0 的那段）直接跳過。"""
    a = np.array([p[0] for p in pts], float)
    b = np.maximum.accumulate(np.array([p[1] for p in pts], float))
    mag = min(abs(effect), float(b[-1]))
    if mag < 1e-6:
        return 0.0
    i0 = int(np.nonzero(b <= 1e-9)[0][-1])
    return math.copysign(float(np.interp(mag, b[i0:], a[i0:])), effect)


def pursuit(route_xy, lookahead_m: float) -> tuple[float, float, float] | None:
    """Pure pursuit：自車座標的路線點（x 前、y 左，公尺）→（曲率 1/m 左正、目標點方位 度 右正、目標點距離）。
    目標點 = 路線上第一個離自車 ≥ lookahead_m 的點；路線太短 → 用最後一點；沒有路線 → None。"""
    if route_xy is None or len(route_xy) < 2:
        return None
    pts = np.asarray(route_xy, float)
    d = np.hypot(pts[:, 0], pts[:, 1])
    idx = np.nonzero(d >= lookahead_m)[0]
    x, y = pts[idx[0]] if len(idx) else pts[-1]
    dd = float(math.hypot(x, y))
    if dd < 1.0:
        return None
    brg = math.degrees(math.atan2(-y, x))
    if x <= 0.0:
        # 目標點在車旁或車後（要迴轉）：2y/d² 這時接近 0 → 會直直往前開、越開越遠（2026-11-21 第四十輪逆向停在
        # 分隔公路上，路線在正後方）。改成往目標那側打滿（正後方 → 往左迴轉：右駕國家的迴轉方向）
        return math.copysign(1.0, y if abs(y) > 0.5 else 1.0), brg, dd
    return 2.0 * y / (dd * dd), brg, dd


def route_is_behind(route_xy, d_m: float = 10.0, min_deg: float = 110.0) -> bool:
    """自車座標的導航線，離自車約 d_m 公尺（沿線）的那一點在車後（方位超過 min_deg）→ 要迴轉。
    看 10 m 處而不是第一點：路線起點就在車頭旁邊，方位很亂。"""
    if route_xy is None or len(route_xy) < 3:
        return False
    p = np.asarray(route_xy, float)
    s = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(p, axis=0).T))])
    if s[-1] < 0.6 * d_m:
        return False
    x = float(np.interp(min(d_m, s[-1]), s, p[:, 0]))
    y = float(np.interp(min(d_m, s[-1]), s, p[:, 1]))
    return abs(math.degrees(math.atan2(y, x))) > min_deg


def route_side(route_xy, d_m: float = 10.0) -> float | None:
    """導航線沿線約 d_m 公尺處的橫向位置（m，左正）：路線往哪一側走。路線太短 → None。"""
    if route_xy is None or len(route_xy) < 2:
        return None
    p = np.asarray(route_xy, float)
    s = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(p, axis=0).T))])
    if s[-1] < 2.0:
        return None
    return float(np.interp(min(d_m, s[-1]), s, p[:, 1]))


def predict_path(route_xy, v: float, yaw_rate: float, tau: float):
    """自車座標的路線（x 前、y 左）→ tau 秒後（車速 v、偏航率 yaw_rate 左正，等速圓弧）的預測車身座標。
    跑到預測位置後面的點丟掉；剩不到 2 點 → 回傳原路線（不要因為預測讓循線斷掉）。"""
    if route_xy is None or len(route_xy) < 2:
        return route_xy
    p = np.asarray(route_xy, float)
    dpsi = yaw_rate * tau
    if abs(yaw_rate) < 1e-4:
        dx, dy = v * tau, 0.0
    else:
        r = v / yaw_rate
        dx, dy = r * math.sin(dpsi), r * (1.0 - math.cos(dpsi))
    c, s_ = math.cos(dpsi), math.sin(dpsi)
    q = p - [dx, dy]
    q = np.stack([q[:, 0] * c + q[:, 1] * s_, -q[:, 0] * s_ + q[:, 1] * c], axis=1)
    keep = q[:, 0] > 0.0
    if keep.sum() < 2:
        return route_xy
    return np.vstack([[[0.0, 0.0]], q[keep]])


def predict_path_cmds(route_xy, v: float, kappas, dt: float):
    """Smith 預估：自車座標的路線（x 前、y 左）→ 照 kappas（每 dt 秒一個曲率，1/m，左正）開過去之後的預測車身座標。
    kappas = 已經送出、這段延遲內才會生效的指令。跑到預測位置後面的點丟掉；剩不到 2 點 → 回傳原路線。"""
    if route_xy is None or len(route_xy) < 2 or not len(kappas):
        return route_xy
    x = y = psi = 0.0
    for k in kappas:
        psi += v * float(k) * dt
        x += v * math.cos(psi) * dt
        y += v * math.sin(psi) * dt
    p = np.asarray(route_xy, float)
    c, s_ = math.cos(psi), math.sin(psi)
    q = p - [x, y]
    q = np.stack([q[:, 0] * c + q[:, 1] * s_, -q[:, 0] * s_ + q[:, 1] * c], axis=1)
    keep = q[:, 0] > 0.0
    if keep.sum() < 2:
        return route_xy
    return np.vstack([[[0.0, 0.0]], q[keep]])


def corner_ahead(route_xy, side: str | None, min_deg: float = 35.0) -> float | None:
    """車頭座標的導航線上，往 side（"left"／"right"）轉了 min_deg（相對車頭）的地方離自車多遠（沿線弧長 m）。
    看到的這段路線都沒轉那麼多 → None。"""
    if route_xy is None or side not in ("left", "right") or len(route_xy) < 3:
        return None
    p = np.asarray(route_xy, float)
    seg = np.diff(p, axis=0)
    s = np.concatenate([[0.0], np.cumsum(np.hypot(seg[:, 0], seg[:, 1]))])
    ang = np.degrees(np.arctan2(seg[:, 1], seg[:, 0])) * (1.0 if side == "left" else -1.0)
    for i in range(len(seg)):
        if s[i] >= 2.0 and ang[i] >= min_deg:  # 開頭 2 m 是「箭頭 → 線頭」補的直線段
            return float(s[i])
    return None


def lane_line_offset(route_xy) -> float | None:
    """導航線在自車旁邊的橫向位置（m，左正）：車頭座標路線上 x = 3–9 m 的點擬合直線、取 x = 0 的截距。
    路線在這段不是直的（已經在轉角）→ None。前 2–3 m 是「箭頭 → 線頭」補上的直線段，不用。"""
    if route_xy is None or len(route_xy) < 3:
        return None
    p = np.asarray(route_xy, float)
    sel = (p[:, 0] >= 3.0) & (p[:, 0] <= 9.0) & (np.abs(p[:, 1]) <= 5.0)
    if int(sel.sum()) < 3:
        return None
    x, y = p[sel, 0], p[sel, 1]
    b, a = np.polyfit(x, y, 1)
    if abs(math.degrees(math.atan(b))) > 12.0:
        return None
    return float(a)


def offset_path(route_xy, off_m: float) -> np.ndarray | None:
    """導航線 → 和它平行、往左偏 off_m（右偏為負）的路徑：保持車子原本的車道位置。
    GTA 的導航線畫在道路中間附近、不是車道上；直接追線會把車拉到路中間（右轉切內側、左轉開到對向）。
    轉角內側偏移量比轉彎半徑大時，平行線會往回折 → 去掉往回走的點。"""
    if route_xy is None or len(route_xy) < 2:
        return None
    p = np.asarray(route_xy, float)
    if abs(off_m) < 1e-3:
        return p
    # 開頭是「箭頭 → 線頭」補上的直線段（車子不在線上時是橫的）：法線會歪，去掉前 2.5 m（pure pursuit 前瞻 ≥ 5 m 用不到）
    s = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(p, axis=0).T))])
    if s[-1] >= 6.0:
        p = p[s >= 2.5]
    t = np.gradient(p, axis=0)
    t = t / np.maximum(np.linalg.norm(t, axis=1, keepdims=True), 1e-9)
    q = p + off_m * np.stack([-t[:, 1], t[:, 0]], axis=1)
    keep = [0]
    for i in range(1, len(q)):
        if float(np.dot(q[i] - q[keep[-1]], t[i])) > 0.05:
            keep.append(i)
    return q[keep] if len(keep) >= 2 else None


def turn_needed(path, d_m: float = 10.0) -> float:
    """車頭還要轉幾度（絕對值）：路徑上離自車約 d_m 處的切線方向（相對車頭）。轉角後半段 heading_change_ahead 看不到
    （剩下的彎在車頭前 2–3 m 內），這個看得到。"""
    if path is None or len(path) < 2:
        return 0.0
    p = np.asarray(path, float)
    d = np.hypot(p[:, 0], p[:, 1])
    i = int(np.clip(np.searchsorted(np.maximum.accumulate(d), d_m), 1, len(p) - 1))
    v = p[i] - p[i - 1]
    return abs(math.degrees(math.atan2(v[1], v[0])))


def heading_change_ahead(path, s0: float = 2.0, s1: float = 12.0) -> float:
    """路徑在弧長 s0 → s1 之間轉了幾度（絕對值）：前方有沒有轉角。"""
    if path is None or len(path) < 3:
        return 0.0
    p = np.asarray(path, float)
    s = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(p, axis=0).T))])
    if s[-1] < s0 + 2.0:
        return 0.0

    def tangent(q: float) -> float:
        i = int(np.clip(np.searchsorted(s, q), 1, len(p) - 1))
        d = p[i] - p[i - 1]
        return math.atan2(d[1], d[0])

    a = tangent(s0) - tangent(min(s1, s[-1]))
    return abs(math.degrees((a + math.pi) % (2 * math.pi) - math.pi))


@dataclass
class FollowConfig:
    """轉接層自己循導航線開（路口轉彎、轉完到看得到車道之前、看不到車道停在路口時）。"""
    look_base_m: float = 4.0  # pure pursuit 前瞻 = clamp(base + per·v, min, max)
    look_per_mps: float = 1.2
    look_min_m: float = 5.0
    look_max_m: float = 9.0
    # 前方有轉角：前瞻縮短（pure pursuit 會往轉角內側切約 R − √(R² − (L/2)²)；R 6 m、L 8 m 切 1.5 m = 開上人行道）
    look_corner_base_m: float = 2.5
    look_corner_per_mps: float = 0.8
    look_corner_min_m: float = 3.5
    look_corner_max_m: float = 5.5
    # 低速滿舵曲率（1/m）：2026-11-20 實測搖桿 0.8–1.0、1.5–6 m/s → 中位 0.08–0.12、p75 0.17（見 LOW_SPEED_CURVE）
    k_full: float = 0.14
    stick_curve: tuple = LOW_SPEED_CURVE  # 搖桿 → 效果比例（低速實測，不要用車道維持的高速曲線）
    stick_max: float = 0.95  # 一般駕駛限制 0.6（約半徑 16 m）轉不過市區路口
    slew_per_s: float = 2.5
    tau_s: float = 0.15  # 曲率低通（路線 10 Hz 更新，一階一階跳）
    turn_kph: float = 9.0  # 前方有轉角
    cruise_kph: float = 13.0
    corner_deg: float = 30.0  # 前方 2–12 m 路徑轉超過這個角度 → 轉角模式（短前瞻、turn_kph）
    corner_off_deg: float = 10.0  # 降到這個角度以下才離開轉角模式（遲滯：彎的後半段只剩 20° 也要繼續短前瞻）
    max_lat_accel: float = 2.0
    hold_s: float = 1.0  # 路線斷了：沿用上一個目標這麼久，之後煞停等路線
    # 延遲補償：搖桿到車子真的轉起來約 0.6–0.9 s（2026-11-20 紀錄：搖桿 → 實際曲率的互相關在 0.6–0.9 s 最大）。
    # 純追蹤只看 4–5 m，車子 2.5 m/s 時延遲內就走掉 1.5–2 m → 每 3–4 s 左右打滿來回（模擬：延遲 0.8 s 時偏 2.1 m）。
    # 先用目前車速、偏航率推算 predict_s 後的車身位置，再從那裡算 pure pursuit
    predict_s: float = 0.7
    # Smith 預估器：預測位置改用「predict_s 秒前到現在送出的指令」一路積分（這些指令在延遲內才會生效），
    # 不再假設目前偏航率不變。2026-11-21 曳引車（延遲約 1.2 s、方向盤轉得慢）用舊法：每 6 s 左右打滿來回
    smith: bool = True
    # 實際滿舵曲率 = plant_gain × k_full（線上辨識更新，opbridge/steerid.py；曳引車約 0.5）
    plant_gain: float = 1.0


class RouteFollower:
    """路徑（車頭座標）→（方向 +右, 油門, 煞車）。inverse_curve：轉向效果比例 → 搖桿量（GTA 搖桿很非線性）。"""

    def __init__(self, cfg: FollowConfig | None = None, inverse_curve=None) -> None:
        """inverse_curve：效果比例 → 搖桿量；None = 用 cfg.stick_curve（低速實測）。"""
        self.cfg = cfg or FollowConfig()
        self.inv = inverse_curve or (lambda e: curve_inverse(self.cfg.stick_curve, e))
        self.reset()

    def reset(self) -> None:
        self.kappa = 0.0
        self.u = 0.0
        self.corner = False
        self.hist: deque = deque()  # (時間, 這個搖桿會產生的曲率 1/m 右正)：Smith 預估用的「還在路上的指令」
        self.t_prev: float | None = None
        self.last: tuple[float, tuple[float, float, float], float] | None = None  # (時間, pursuit 結果, 目標車速)
        self.info: dict = {}

    def lookahead(self, v: float, corner: bool = False) -> float:
        c = self.cfg
        v = max(v, 0.0)
        if corner:
            return min(c.look_corner_max_m, max(c.look_corner_min_m, c.look_corner_base_m + c.look_corner_per_mps * v))
        return min(c.look_max_m, max(c.look_min_m, c.look_base_m + c.look_per_mps * v))

    def step(self, now: float, path, v: float, yaw_rate: float | None = None) -> tuple[float, float, float]:
        """yaw_rate：量到的偏航率（rad/s，左正）。有給 → 延遲補償（從 predict_s 後的預測位置算 pursuit）。"""
        c = self.cfg
        dt = 0.01 if self.t_prev is None else min(0.1, max(0.0, now - self.t_prev))
        self.t_prev = now
        pp, v_t = None, None
        if path is not None and c.predict_s > 0:
            ks = self._pending(now) if c.smith else None
            if ks is not None:
                path = predict_path_cmds(path, max(0.0, v), ks, 0.05)
            elif yaw_rate is not None:
                path = predict_path(path, max(0.0, v), yaw_rate, c.predict_s)
        if path is not None:
            ahead = max(heading_change_ahead(path), turn_needed(path))
            self.corner = ahead >= (c.corner_off_deg if self.corner else c.corner_deg)
            pp = pursuit(path, self.lookahead(v, self.corner))
            if pp is not None:
                v_t = (c.turn_kph if self.corner else c.cruise_kph) / 3.6
                self.last = (now, pp, v_t)
        if pp is not None:
            pass
        elif self.last is not None and now - self.last[0] <= c.hold_s:
            _, pp, v_t = self.last
        if pp is None:  # 沒有路線：方向回正、煞停（停住後放開，L2 在靜止時是倒車）
            self.kappa += (0.0 - self.kappa) * min(1.0, dt / c.tau_s)
            self.info = {"lost": True}
            return self._stick(0.0, dt), 0.0, (0.3 if v > 0.6 else 0.0)
        k_max = c.k_full * c.plant_gain  # 這台車滿舵轉得到的曲率
        k = float(np.clip(pp[0], -k_max, k_max))
        self.kappa += (k - self.kappa) * min(1.0, dt / c.tau_s)
        if abs(self.kappa) > 1e-3:
            v_t = min(v_t, math.sqrt(c.max_lat_accel / abs(self.kappa)))
        e = v_t - v
        if v < 0.4 and e > 0:
            thr, brk = 0.26, 0.0  # 起步（GTA 油門 < 0.2 推不動）
        elif e > -0.8:
            thr, brk = float(np.clip(0.14 + 0.12 * e, 0.0, 0.30)), 0.0
        else:
            thr, brk = 0.0, (float(np.clip(0.15 + 0.1 * -e, 0.0, 0.4)) if v > 0.6 else 0.0)
        self.info = {"brg": round(pp[1], 1), "look": round(pp[2], 1), "k": round(self.kappa, 4), "v_t": round(v_t * 3.6, 1)}
        return self._stick(-self.kappa, dt), thr, brk

    def _pending(self, now: float):
        """Smith 預估：接下來 predict_s 秒會生效的曲率（左正，每 0.05 s 一個）= [now − predict_s, now) 送出的指令。
        指令紀錄還不夠長（剛開始循線）→ None（改用偏航率外插）。"""
        c = self.cfg
        if not self.hist or self.hist[0][0] > now - c.predict_s + 0.1:
            return None
        ts = np.array([h[0] for h in self.hist])
        ks = np.array([h[1] for h in self.hist])
        q = np.arange(now - c.predict_s, now, 0.05)
        i = np.clip(np.searchsorted(ts, q, side="right") - 1, 0, len(ts) - 1)  # 每個時刻當時有效的指令（零階保持）
        return -ks[i]  # 右正 → 左正

    def effect(self, u: float) -> float:
        """搖桿量 → 名目曲率（1/m，右正，不含 plant_gain）：線上辨識拿來跟實際曲率比。"""
        return curve_effect(self.cfg.stick_curve, u) * self.cfg.k_full

    def _stick(self, kappa_right: float, dt: float) -> float:
        c = self.cfg
        eff = max(-1.0, min(1.0, kappa_right / (c.k_full * c.plant_gain)))
        u = math.copysign(self.inv(abs(eff)), eff)
        u = max(-c.stick_max, min(c.stick_max, u))
        du = c.slew_per_s * dt
        self.u = max(self.u - du, min(self.u + du, u))
        if self.t_prev is not None:
            self.hist.append((self.t_prev, self.effect(self.u) * c.plant_gain))
            while self.hist and self.hist[0][0] < self.t_prev - 3.0:
                self.hist.popleft()
        return self.u


@dataclass
class TurnConfig:
    approach_m: float = 70.0  # 這麼近開始減速
    turn_kph: float = 15.0  # 接近路口的巡航速度
    start_m: float = 12.0  # GPS 距離 ≤ 這個 → 開始循線（循線在轉角前 4–6 m 才開始打方向，之前就是沿線直走）
    corner_max_m: float = 30.0  # 小地圖上往指示方向的轉角要在這麼近以內（確認是這個路口；遠處小地圖被壓縮）
    lost_s: float = 4.0  # 指示消失這麼久 → 放棄
    cooldown_s: float = 5.0  # 轉完後這麼久不再觸發（指示框還在更新）
    next_jump_m: float = 30.0  # 指示距離突然變大這麼多 → 已經是下一個指示了
    manual_done_dir: float = 12.0  # 循線目標點方位回到 ±這麼多度內…
    manual_done_turned: float = 35.0  # …而且車頭已經轉了這麼多 → 轉完
    manual_min_s: float = 1.5
    manual_max_s: float = 14.0
    manual_max_deg: float = 110.0
    # 轉完（或停在路口看不到車道）但 openpilot 還看不到車道：繼續循導航線開，看得到對齊的車道 lane_ok_s 秒再交回
    lane_ok_s: float = 1.0
    # 循線最久這麼久就交回（停下來等 openpilot）。20 s 時在沒標線的路、停車場裡每 20 s 停一次、7–15 s 才重新循線
    # （2026-11-21 第七十一輪）；循線期間 openpilot 一看到對齊的車道就會接手，不需要靠逾時給它機會
    exit_max_s: float = 45.0
    hold_max_s: float = 30.0  # openpilot 停著（紅燈）最多等這麼久再開始轉


class TurnAssist:
    def __init__(self, cfg: TurnConfig | None = None) -> None:
        self.cfg = cfg or TurnConfig()
        self.phase = ""  # "" / "approach" / "manual" / "exit" / "cooldown"
        self.t_lane: float | None = None
        self.side: str | None = None
        self.dist: float | None = None
        self.t_phase = 0.0
        self.t_seen = -1e9
        self.heading0 = 0.0
        self.turned_deg = 0.0
        self.hold_t: float | None = None  # 接近路口時 openpilot 停著（紅燈）從什麼時候開始等
        self.last_event = ""
        self.done: tuple[str, float] | None = None  # (剛轉完的方向, 時間)：同一個指示還留在畫面上時不要再轉一次
        self._pred: tuple[float, float] | None = None  # (時間, 預測距離)：用車速往前推，擋掉 OCR 偶發讀錯
        self._odd: list[float] = []  # 連續對不上預測的讀數（兩筆互相一致 → 真的換了指示）

    def _filter(self, now: float, instr, v_mps: float):
        """距離讀數 → 預測一致就採用；單筆跳很多（例：69 m 讀成 1 m）就丟掉；連續兩筆一致的跳變 = 新指示。"""
        if instr is None or instr.dist_m is None:
            if self._pred is not None and now - self._pred[0] > 2.0:
                self._pred, self._odd = None, []  # 指示消失一陣子：下一個指示從頭開始
            return instr
        if self._pred is None:
            self._pred = (now, instr.dist_m)
            return instr
        t0, d0 = self._pred
        pred = max(0.0, d0 - v_mps * max(0.0, now - t0))
        if abs(instr.dist_m - pred) <= 12.0 + 0.5 * v_mps * max(0.0, now - t0):
            self._pred, self._odd = (now, instr.dist_m), []
            return instr
        self._odd.append(instr.dist_m)
        if len(self._odd) >= 2 and abs(self._odd[-1] - self._odd[-2]) <= 15.0:
            self._pred, self._odd = (now, instr.dist_m), []
            return instr
        self._pred = (now, pred)
        return type(instr)(instr.side, pred, getattr(instr, "kind", "turn"))  # 先用預測值

    @property
    def blinker(self) -> str | None:
        """只在轉接層自己過彎時打（openpilot 已解除）：openpilot 收到方向燈會變成轉彎意圖，模型會提早轉。"""
        return self.side if self.phase == "manual" else None

    @property
    def cruise_kph(self) -> float | None:
        return self.cfg.turn_kph if self.phase == "approach" else None

    @property
    def active(self) -> bool:
        return self.phase in ("approach", "manual", "exit")


    @property
    def manual(self) -> bool:
        """轉接層自己在開（循導航線）：路口轉彎（manual）或轉完到看得到車道之前（exit）。openpilot 解除。"""
        return self.phase in ("manual", "exit")

    def start_crawl(self, now: float, why: str) -> bool:
        """停在路口、openpilot 看不到車道（不能接手）→ 循導航線慢慢開到看得到車道為止。"""
        if self.phase:
            return False
        self.side, self.t_lane = None, None
        self._go("exit", now, why)
        return True

    def _go(self, phase: str, now: float, why: str) -> None:
        if phase == "cooldown" and self.side in ("left", "right"):
            self.done = (self.side, now)
        self.phase, self.t_phase = phase, now
        self.last_event = why

    def cancel(self, now: float, why: str = "cancelled") -> None:
        """立刻結束（例：駕駛關掉自動駕駛）：方向燈、降速、駕駛接手轉彎全部停止。"""
        self._go("", now, why)
        self.side = None

    def _finish(self, now: float, lane_ok: bool, why: str) -> None:
        """轉完：openpilot 看得到車道 → 冷卻（交回）；看不到 → 繼續循線開到看得到為止。"""
        if lane_ok:
            self._go("cooldown", now, why)
        else:
            self.done = (self.side, now) if self.side in ("left", "right") else self.done
            self.t_lane = None
            self._go("exit", now, why + "; following the route until openpilot sees a lane")

    def update(self, now: float, instr, heading_rad: float, v_mps: float, engaged: bool,
               desire_p: float | None = None, route_dir: float | None = None, lane_ok: bool = False,
               corner_m: float | None = None, hold: bool = False) -> str:
        """instr：TurnInstr（新鮮的）或 None；heading_rad：車頭航向（左正；鏡頭航向 − 小地圖箭頭角）；
        desire_p：（不用了，保留參數）；route_dir：循線目標點的方位（度，右正，車頭座標）；
        lane_ok：openpilot 看得到和車頭對齊的車道；corner_m：小地圖導航線上「往指示方向的轉角」離自車多遠（沿線 m）。
        回傳目前階段。"""
        c = self.cfg
        instr = self._filter(now, instr, v_mps)
        if self.phase == "cooldown":  # 冷卻：不管 openpilot 有沒有接合（駕駛接手轉彎時它本來就是解除的）
            if now - self.t_phase >= c.cooldown_s:
                self._go("", now, "")
            return self.phase
        if self.phase == "exit":  # 轉接層循線開，等 openpilot 看得到車道
            if lane_ok:
                self.t_lane = self.t_lane if self.t_lane is not None else now
                if now - self.t_lane >= c.lane_ok_s:
                    self._go("cooldown", now, "lane found: openpilot takes over")
            else:
                self.t_lane = None
            if self.phase == "exit" and now - self.t_phase > c.exit_max_s:
                self._go("cooldown", now, f"no lane after {c.exit_max_s:.0f} s of route following")
            return self.phase
        if self.phase == "manual":  # 駕駛接手：openpilot 是解除的，不看 engaged
            sign = 1.0 if self.side == "left" else -1.0
            self.turned_deg = math.degrees(sign * (heading_rad - self.heading0))
            el = now - self.t_phase
            if route_dir is not None and abs(route_dir) <= c.manual_done_dir and el >= c.manual_min_s and \
                    self.turned_deg >= c.manual_done_turned:
                self._finish(now, lane_ok, f"driver turn done (route ahead {route_dir:+.0f} deg, yaw {self.turned_deg:.0f} deg)")
            elif self.turned_deg >= c.manual_max_deg:
                self._finish(now, lane_ok, f"driver turn done (yaw {self.turned_deg:.0f} deg)")
            elif el > c.manual_max_s:
                self._finish(now, lane_ok, f"driver turn timeout ({c.manual_max_s:.0f} s)")
            return self.phase
        if not engaged:
            if self.phase:
                self._go("", now, "disengaged")
            self.side = None
            return self.phase
        turnable = (instr is not None and instr.side in ("left", "right") and instr.dist_m is not None
                    and getattr(instr, "kind", "turn") == "turn")  # 靠左／靠右行駛不是路口轉彎
        if turnable and self.done is not None:
            side0, t0 = self.done
            if instr.side == side0 and instr.dist_m <= 25.0 and now - t0 < 20.0:
                turnable = False  # 剛轉完的那個指示（GTA 轉完後還會顯示「0 公尺」好幾秒）
            elif instr.dist_m > 30.0 or instr.side != side0 or now - t0 >= 20.0:
                self.done = None
        if turnable:
            self.t_seen = now
        if self.phase == "cooldown":
            if now - self.t_phase >= c.cooldown_s:
                self._go("", now, "")
            return self.phase
        if self.phase == "":
            if turnable and instr.dist_m <= c.approach_m:
                self.side, self.dist = instr.side, instr.dist_m
                self.hold_t = None
                self._go("approach", now, f"turn {instr.side} in {instr.dist_m:.0f} m: slowing to {c.turn_kph:.0f} km/h")
            return self.phase
        if self.phase == "approach":
            if now - self.t_seen > c.lost_s:
                self._go("", now, "instruction lost")
                return self.phase
            if turnable:
                if instr.dist_m > self.dist + c.next_jump_m:  # 指示換了（例：重算路線）→ 重新開始
                    self._go("", now, "instruction changed")
                    return self.phase
                self.side, self.dist = instr.side, instr.dist_m
            if self.dist is not None and self.dist <= c.start_m and corner_m is not None and corner_m <= c.corner_max_m:
                # openpilot 正在停（紅燈、停止線、前車）：先別接手轉彎 —— 循線不看紅綠燈（2026-11-20 清晨紅燈左轉）。
                # 等它要走了再轉；最多等 hold_max_s（模型在沒號誌的路口停住不走時不要卡死）
                if hold and (self.hold_t is None or now - self.hold_t < c.hold_max_s):
                    if self.hold_t is None:
                        self.hold_t = now
                        self.last_event = f"turn {self.side}: waiting, openpilot is stopping (red light / stop line / traffic)"
                    return self.phase
                self.hold_t = None
                self.heading0, self.turned_deg = heading_rad, 0.0
                self._go("manual", now, f"turn {self.side}: corner {corner_m:.0f} m ahead on the minimap "
                                        f"(GPS {self.dist:.0f} m) -> following the route through it")
            return self.phase
        return self.phase


@dataclass
class KeepConfig:
    trigger_m: float = 300.0  # 「靠左／靠右行駛」在這麼近以內開始換到那一側的最外車道
    give_up_m: float = 25.0  # 太近了就不換（來不及）
    min_kph: float = 35.0  # openpilot 換車道最低 32 km/h
    outer_gap_m: float = 1.8  # 這一側的車道線到路緣 < 這個 → 已經在最外側車道
    nudge_s: float = 0.5  # 打方向燈後輕推方向盤多久
    torque: int = 1600  # 模擬駕駛扭力（Civic 門檻 1200；正 = 往左）
    max_changes: int = 3
    settle_s: float = 3.0  # 一次換完後等多久再判斷要不要再換


class KeepAssist:
    """導航「靠左／靠右行駛」（交流道出口、岔路）→ 用 openpilot 自己的變換車道（方向燈＋方向盤輕推）換到那一側。

    openpilot 的換車道：車速 ≥ 32 km/h 打方向燈 → preLaneChange → 駕駛往那邊施力 → laneChangeStarting
    → 模型換道。這裡模擬駕駛的方向燈與扭力；換完（laneChangeState 回到 off／pre）且還不是最外側就再換一次。"""

    def __init__(self, cfg: KeepConfig | None = None) -> None:
        self.cfg = cfg or KeepConfig()
        self.side: str | None = None
        self.phase = ""  # "" / "signal"（打方向燈＋輕推）/ "changing" / "settle" / "hold"（已在最外側，等指示結束）
        self.t_phase = 0.0
        self.changes = 0
        self.last_event = ""

    @property
    def blinker(self) -> str | None:
        return self.side if self.phase in ("signal", "changing") else None

    def torque(self, now: float) -> int:
        if self.phase == "signal" and now - self.t_phase < self.cfg.nudge_s:
            return self.cfg.torque if self.side == "left" else -self.cfg.torque
        return 0

    def _go(self, phase: str, now: float, why: str = "") -> None:
        self.phase, self.t_phase = phase, now
        if why:
            self.last_event = why

    def update(self, now: float, instr, v_mps: float, engaged: bool, outer_gap: float | None,
               lc_state: int, left_yellow: bool = False) -> str:
        """outer_gap：指示那一側的「車道線到路緣」距離（m，None = 看不到）；lc_state：modelV2.meta.laneChangeState；
        left_yellow：左邊緊鄰的是黃線（雙向道路的中線）→ 左邊是對向車道，不往左換（2026-11-20 雙線道上越過雙黃線）。"""
        c = self.cfg
        keep = (instr is not None and getattr(instr, "kind", "") == "keep" and instr.side in ("left", "right")
                and instr.dist_m is not None)
        if not engaged or not keep or instr.dist_m > c.trigger_m:
            if self.phase:
                self._go("", now, "keep done" if self.phase == "hold" else "keep cancelled")
            self.side, self.changes = None, 0
            return self.phase
        if self.side != instr.side:
            self.side, self.changes = instr.side, 0
            self._go("", now)
        outermost = outer_gap is not None and outer_gap < c.outer_gap_m
        if self.side == "left" and left_yellow and self.phase in ("", "signal"):
            if self.phase == "signal" or self.last_event != "keep left: the line on the left is yellow (oncoming lane)":
                self._go("hold", now, "keep left: the line on the left is yellow (oncoming lane)")
            return self.phase
        if self.phase == "":
            if outermost:
                self._go("hold", now, f"keep {self.side}: already in the outer lane")
            elif instr.dist_m < c.give_up_m or v_mps * 3.6 < c.min_kph or self.changes >= c.max_changes:
                pass
            else:
                self._go("signal", now, f"keep {self.side} in {instr.dist_m:.0f} m: lane change {self.changes + 1}")
        elif self.phase == "signal":
            if lc_state >= 2:  # laneChangeStarting / Finishing
                self._go("changing", now)
            elif now - self.t_phase > 3.0:  # openpilot 沒開始換（車速不夠、旁邊有車…）→ 放下方向燈，等一下再試
                self._go("settle", now, f"keep {self.side}: lane change did not start")
        elif self.phase == "changing":
            if lc_state < 2 or now - self.t_phase > 10.0:
                self.changes += 1
                self._go("settle", now, f"keep {self.side}: lane change {self.changes} done")
        elif self.phase == "settle":
            if now - self.t_phase >= c.settle_s:
                self._go("hold" if outermost else "", now)
        elif self.phase == "hold" and not outermost and self.changes < c.max_changes:
            self._go("", now)
        return self.phase
