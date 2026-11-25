#!/usr/bin/env python3
"""轉向的線上辨識：這台車的「搖桿 → 車身曲率」延遲與增益（每台車不同，車道維持以外的循線控制要用）。

為什麼：循線（opbridge/turnassist.py RouteFollower）的延遲補償與滿舵曲率原本是轎車實測的常數
（延遲 0.7 s、滿舵 0.14 1/m）。2026-11-21 換開曳引車：方向盤轉得慢，偏航反應晚了約 1.2 s、
滿舵曲率只有一半 → 循線每 6 s 左右打滿來回（63% 的時間搖桿在 ±0.9 以上）。
openpilot 自己的 lagd 也是這樣學延遲，但只在 openpilot 接合轉向時學；循線是轉接層自己的控制器。

做法（跟 lagd 一樣用互相關）：
- 每個控制 tick 記錄（時間、指令的名目曲率、量到的車身曲率 = −偏航率 / 車速），只收 1–12 m/s；
- 每 2 s 在最近 24 s 上重取樣（0.05 s），對 0.2–2.0 s 的每個延遲算相關係數，取最大的；
- 指令要夠「動」（標準差 ≥ 0.02 1/m）、峰值相關 ≥ 0.55、配對樣本 ≥ 8 s 才採用；
- 增益 = 那個延遲下實際曲率對名目曲率的迴歸斜率；延遲、增益各自指數平滑，夾在合理範圍。
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass

import numpy as np


@dataclass
class SteerIdConfig:
    window_s: float = 24.0
    dt: float = 0.05
    lag_min_s: float = 0.2
    lag_max_s: float = 2.0
    min_v: float = 1.0  # m/s：太慢時偏航率 / 車速很吵
    max_v: float = 12.0
    min_cmd_std: float = 0.02  # 1/m：指令要有變化才辨識得出來
    min_corr: float = 0.55
    min_pairs_s: float = 8.0  # 有效配對至少這麼多秒
    gap_s: float = 0.15  # 取樣點離最近的紀錄超過這個 → 無效（中間斷掉）
    every_s: float = 2.0
    alpha: float = 0.35  # 平滑
    lag_bounds: tuple = (0.3, 1.8)
    gain_bounds: tuple = (0.3, 2.0)


class SteerId:
    def __init__(self, cfg: SteerIdConfig | None = None) -> None:
        self.cfg = cfg or SteerIdConfig()
        self.buf: deque = deque()  # (t, 名目曲率 右正, 實際曲率 右正)
        self.lag: float | None = None
        self.gain: float | None = None
        self.corr = 0.0
        self.n = 0  # 採用了幾次
        self.t_last = -1e9

    def add(self, t: float, k_cmd: float, yaw_rate: float | None, v: float) -> None:
        """k_cmd：這個 tick 送出的搖桿的名目曲率（1/m 右正）；yaw_rate：量到的偏航率（rad/s 左正）。"""
        c = self.cfg
        if yaw_rate is None or not (c.min_v <= v <= c.max_v) or not math.isfinite(yaw_rate):
            return
        self.buf.append((t, float(k_cmd), -float(yaw_rate) / v))
        while self.buf and self.buf[0][0] < t - c.window_s:
            self.buf.popleft()

    def update(self, now: float) -> bool:
        """每 every_s 估一次；有新的採用 → True（self.lag / self.gain 更新）。"""
        c = self.cfg
        if now - self.t_last < c.every_s or len(self.buf) < 20:
            return False
        self.t_last = now
        est = estimate(np.array(self.buf), c)
        if est is None:
            return False
        lag, gain, corr = est
        lag = min(max(lag, c.lag_bounds[0]), c.lag_bounds[1])
        gain = min(max(gain, c.gain_bounds[0]), c.gain_bounds[1])
        a = c.alpha if self.n else 1.0
        self.lag = lag if self.lag is None else (1 - a) * self.lag + a * lag
        self.gain = gain if self.gain is None else (1 - a) * self.gain + a * gain
        self.corr = corr
        self.n += 1
        return True


def estimate(rows: np.ndarray, c: SteerIdConfig) -> tuple[float, float, float] | None:
    """rows：N×3（t, 名目曲率, 實際曲率）→（延遲 s, 增益, 峰值相關）；資料不夠 → None。"""
    t = rows[:, 0]
    if t[-1] - t[0] < c.min_pairs_s + c.lag_max_s:
        return None
    grid = np.arange(t[0], t[-1], c.dt)
    j = np.clip(np.searchsorted(t, grid), 1, len(t) - 1)
    near = np.minimum(np.abs(t[j] - grid), np.abs(t[j - 1] - grid))
    ok = near <= c.gap_s
    u = np.interp(grid, t, rows[:, 1])
    y = np.interp(grid, t, rows[:, 2])
    if float(np.std(u[ok])) < c.min_cmd_std:
        return None
    best = None
    for L in range(int(round(c.lag_min_s / c.dt)), int(round(c.lag_max_s / c.dt)) + 1):
        m = ok[:-L] & ok[L:]
        if m.sum() * c.dt < c.min_pairs_s:
            continue
        x, z = u[:-L][m], y[L:][m]
        sx, sz = float(np.std(x)), float(np.std(z))
        if sx < 1e-6 or sz < 1e-6:
            continue
        r = float(np.mean((x - x.mean()) * (z - z.mean())) / (sx * sz))
        if best is None or r > best[2]:
            best = (L * c.dt, float(np.sum(x * z) / np.sum(x * x)), r)
    if best is None or best[2] < c.min_corr:
        return None
    return best


@dataclass
class GainAdaptConfig:
    """openpilot 接合時的轉向增益線上校正（車道維持那條路：openpilot 曲率 → 搖桿）。"""
    bands: tuple = ((3.0, 8.0), (8.0, 12.0), (12.0, 20.0), (20.0, 45.0))  # m/s
    every_s: float = 3.0
    min_corr: float = 0.8
    lag_bounds: tuple = (0.2, 1.5)
    step_bounds: tuple = (0.8, 1.25)  # 每次最多改 ±20–25%
    damping: float = 0.5  # 新比例 = 舊比例 × 估計值^damping
    scale_bounds: tuple = (0.6, 1.8)


class GainAdapter:
    """分車速段估「實際曲率 / 要求曲率」（互相關，延遲 0.2–1.5 s），把該段的增益比例往 1 拉：
    實際轉太多（> 1）→ 比例變大 → 同樣的曲率給比較小的搖桿。每次更新後清掉該段的資料（舊資料是用舊比例開的）。

    為什麼：搖桿 → 曲率的對應表是用某一台轎車量的，換車（卡車、廂型車、跑車）或換車速段就不準。
    2026-11-21 紀錄：GTA 實車 3–8 m/s 實際是要求的 1.7 倍、8–20 m/s 1.2 倍；另一台車 0.94–1.04；
    模擬器 1.25–1.6 倍 → 過彎轉過頭、衝到隔壁車道就留在那裡。openpilot 的 torqued 對扭力車做的是同一件事。"""

    def __init__(self, cfg: GainAdaptConfig | None = None) -> None:
        self.cfg = cfg or GainAdaptConfig()
        self.scales = [1.0] * len(self.cfg.bands)
        self.bufs: list[deque] = [deque() for _ in self.cfg.bands]
        self.t_last = -1e9
        self.n_updates = 0
        self.last_est: list = [None] * len(self.cfg.bands)

    def reset(self) -> None:
        self.__init__(self.cfg)

    def _band(self, v: float) -> int | None:
        for i, (lo, hi) in enumerate(self.cfg.bands):
            if lo <= v < hi:
                return i
        return None

    def add(self, t: float, k_req: float, yaw_rate: float | None, v: float) -> None:
        """k_req：openpilot 要的曲率（1/m，右正）；yaw_rate：量到的偏航率（rad/s，左正）。"""
        i = self._band(v)
        if i is None or yaw_rate is None or not math.isfinite(yaw_rate):
            return
        b = self.bufs[i]
        b.append((t, float(k_req), -float(yaw_rate) / max(v, 0.5)))
        while b and b[0][0] < t - 30.0:
            b.popleft()

    def update(self, now: float) -> bool:
        c = self.cfg
        if now - self.t_last < c.every_s:
            return False
        self.t_last = now
        changed = False
        for i, (lo, hi) in enumerate(c.bands):
            b = self.bufs[i]
            if len(b) < 60:
                continue
            icfg = SteerIdConfig(min_v=lo, max_v=hi, min_cmd_std=0.002, min_pairs_s=6.0,
                                 lag_min_s=c.lag_bounds[0], lag_max_s=c.lag_bounds[1], gap_s=0.25)
            est = estimate(np.array(b), icfg)
            if est is None:
                continue
            lag, gain, corr = est
            self.last_est[i] = (round(lag, 2), round(gain, 2), round(corr, 2))
            if corr < c.min_corr or not (c.lag_bounds[0] < lag < c.lag_bounds[1]) or gain <= 0:
                continue
            step = min(max(gain, c.step_bounds[0]), c.step_bounds[1]) ** c.damping
            new = min(max(self.scales[i] * step, c.scale_bounds[0]), c.scale_bounds[1])
            if abs(new - self.scales[i]) > 1e-3:
                self.scales[i] = new
                changed = True
            b.clear()  # 之後的資料才是新比例開出來的
        if changed:
            self.n_updates += 1
        return changed

    def scale(self, v: float) -> float:
        """車速 v 的增益比例（各段中心之間線性內插）。"""
        centers = [0.5 * (lo + hi) for lo, hi in self.cfg.bands]
        return float(np.interp(v, centers, self.scales))
