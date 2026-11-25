"""NPC 車流：沿固定車道行駛的盒子車，IDM 跟車＋彎道限速（給前車距離／TTC 測試用）。"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .course import Course

# GTA 風格的車色（BGR）
NPC_COLORS: list[tuple[int, int, int]] = [
    (222, 222, 222),  # 白
    (42, 42, 44),  # 黑
    (170, 170, 166),  # 銀
    (150, 82, 32),  # 藍
    (40, 44, 176),  # 紅
    (32, 188, 232),  # 計程車黃
    (60, 108, 46),  # 綠
    (84, 84, 86),  # 深灰
    (120, 60, 110),  # 紫
]


@dataclass
class NpcParams:
    length: float = 4.5
    width: float = 1.85
    height: float = 1.45
    v_min: float = 11.0  # 期望速度範圍（m/s）
    v_max: float = 20.0
    accel_max: float = 1.6  # IDM a
    decel_comf: float = 2.5  # IDM b
    time_headway: float = 1.5  # IDM T
    min_gap: float = 4.0  # IDM s0
    decel_max: float = 9.0
    lat_accel_max: float = 2.5  # 彎道限速 v = sqrt(a/|κ|)
    curve_lookahead: float = 60.0
    same_dir_frac: float = 0.67  # 同向車比例（其餘為對向車）
    spawn_clear_ahead: float = 80.0  # 自車前後的淨空區（同向車道）
    spawn_clear_behind: float = 40.0
    min_spacing: float = 40.0  # 同車道 NPC 最小間距


@dataclass
class Npc:
    id: int
    s: float  # 沿賽道（中心線）位置
    d: float  # 車道中心橫向位置
    direction: int  # +1 同向、-1 對向
    lane: int
    v: float
    v_des: float
    color: tuple[int, int, int]
    accel: float = 0.0
    x: float = 0.0
    y: float = 0.0
    psi: float = 0.0

    @property
    def braking(self) -> bool:
        return self.accel < -0.6


class NpcTraffic:
    def __init__(self, course: Course, n: int, rng: np.random.Generator, ego_s: float, params: NpcParams | None = None) -> None:
        self.course = course
        self.p = params or NpcParams()
        self.npcs: list[Npc] = []
        L = course.length
        lay = course.layout
        # 彎道限速表（2 m 格點，前視窗內取最小）
        cs = course.samples(2.0)
        self._ds = L / len(cs.s)
        with np.errstate(divide="ignore"):
            vc = np.sqrt(self.p.lat_accel_max / np.maximum(np.abs(cs.kappa), 1e-9))
        w = max(1, int(self.p.curve_lookahead / self._ds))
        n_s = len(vc)
        ext = np.concatenate([vc, vc[:w]])
        fwd = np.array([ext[i : i + w + 1].min() for i in range(n_s)])
        ext_b = np.concatenate([vc[-w:], vc])
        bwd = np.array([ext_b[i : i + w + 1].min() for i in range(n_s)])
        self._vlim = {1: fwd, -1: bwd}

        placed: dict[tuple[int, int], list[float]] = {}
        for i in range(n):
            direction = 1 if rng.random() < self.p.same_dir_frac else -1
            lane = int(rng.integers(0, lay.lanes_per_dir))
            for _ in range(200):
                s = float(rng.uniform(0, L))
                if direction > 0:
                    rel = (s - ego_s) % L
                    if rel < self.p.spawn_clear_ahead or rel > L - self.p.spawn_clear_behind:
                        continue
                others = placed.get((direction, lane), [])
                if all(min(abs(s - o), L - abs(s - o)) >= self.p.min_spacing for o in others):
                    break
            placed.setdefault((direction, lane), []).append(s)
            v_des = float(rng.uniform(self.p.v_min, self.p.v_max))
            npc = Npc(i, s, lay.lane_center(lane, direction), direction, lane, 0.0, v_des, NPC_COLORS[int(rng.integers(len(NPC_COLORS)))])
            npc.v = min(v_des, self.speed_limit(npc))
            self._update_pose(npc)
            self.npcs.append(npc)

    def speed_limit(self, npc: Npc) -> float:
        i = int((npc.s % self.course.length) / self._ds) % len(self._vlim[1])
        return float(self._vlim[npc.direction][i])

    def _update_pose(self, npc: Npc) -> None:
        x, y, psi = self.course.pose(npc.s, npc.d)
        npc.x, npc.y = x, y
        npc.psi = psi if npc.direction > 0 else (psi + math.pi) % (2 * math.pi) - math.pi

    def step(self, dt: float, ego_s: float, ego_d: float, ego_v_along: float, ego_len: float) -> None:
        """IDM 跟車。ego_v_along：自車沿賽道方向的速度（倒車／逆向為負）。"""
        p, L = self.p, self.course.length
        lay = self.course.layout
        # 依（方向, 車道）分組，沿行進方向排序；自車若壓到該車道也算一台
        groups: dict[tuple[int, int], list[tuple[float, float, float]]] = {}
        for npc in self.npcs:
            pos = npc.s if npc.direction > 0 else L - npc.s
            groups.setdefault((npc.direction, npc.lane), []).append((pos, npc.v, p.length, npc))
        for direction in (1, -1):
            for lane in range(lay.lanes_per_dir):
                if abs(ego_d - lay.lane_center(lane, direction)) < 0.5 * lay.lane_width + 0.6:
                    pos = ego_s if direction > 0 else L - ego_s
                    groups.setdefault((direction, lane), []).append((pos, direction * ego_v_along, ego_len, None))
        a_ref = math.sqrt(p.accel_max * p.decel_comf)
        for members in groups.values():
            members.sort(key=lambda t: t[0])
            m = len(members)
            for k, (pos, v, length, npc) in enumerate(members):
                if npc is None:
                    continue
                v0 = max(1.0, min(npc.v_des, self.speed_limit(npc)))
                free = 1.0 - (max(v, 0.0) / v0) ** 4
                inter = 0.0
                if m > 1:
                    lpos, lv, llen, _ = members[(k + 1) % m]
                    gap = (lpos - pos) % L - 0.5 * (length + llen)
                    gap = max(gap, 0.1)
                    s_star = p.min_gap + max(0.0, v * p.time_headway + v * (v - lv) / (2 * a_ref))
                    inter = (s_star / gap) ** 2
                acc = p.accel_max * (free - inter)
                npc.accel = max(-p.decel_max, min(p.accel_max, acc))
        for npc in self.npcs:
            npc.v = max(0.0, npc.v + npc.accel * dt)
            npc.s = (npc.s + npc.direction * npc.v * dt) % L
            self._update_pose(npc)

    def lead_for(self, ego_s: float, ego_d: float, ego_v: float, ego_len: float, corridor: float = 1.9, max_dist: float = 200.0) -> dict | None:
        """自車正前方（橫向重疊）的同向 NPC：回傳距離（車尾到車頭）、速度、TTC。"""
        L = self.course.length
        best = None
        for npc in self.npcs:
            if npc.direction < 0 or abs(npc.d - ego_d) > corridor:
                continue
            gap = (npc.s - ego_s) % L - 0.5 * (ego_len + self.p.length)
            if gap < -0.5 * (ego_len + self.p.length) or gap > max_dist:
                continue
            if best is None or gap < best[0]:
                best = (gap, npc)
        if best is None:
            return None
        gap, npc = best
        closing = ego_v - npc.v
        ttc = gap / closing if closing > 0.05 and gap > 0 else None
        return {"id": npc.id, "dist_m": round(gap, 3), "v": round(npc.v, 3), "rel_v": round(npc.v - ego_v, 3), "ttc_s": None if ttc is None else round(ttc, 3)}
