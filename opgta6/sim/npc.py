"""NPC traffic: box cars driving in fixed lanes, IDM car following + curve speed limits (for lead distance / TTC tests)."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .course import Course

# GTA-style car colors (BGR)
NPC_COLORS: list[tuple[int, int, int]] = [
    (222, 222, 222),  # white
    (42, 42, 44),  # black
    (170, 170, 166),  # silver
    (150, 82, 32),  # blue
    (40, 44, 176),  # red
    (32, 188, 232),  # taxi yellow
    (60, 108, 46),  # green
    (84, 84, 86),  # dark gray
    (120, 60, 110),  # purple
]


@dataclass
class NpcParams:
    length: float = 4.5
    width: float = 1.85
    height: float = 1.45
    v_min: float = 11.0  # desired speed range (m/s)
    v_max: float = 20.0
    accel_max: float = 1.6  # IDM a
    decel_comf: float = 2.5  # IDM b
    time_headway: float = 1.5  # IDM T
    min_gap: float = 4.0  # IDM s0
    decel_max: float = 9.0
    lat_accel_max: float = 2.5  # curve speed limit v = sqrt(a/|kappa|)
    curve_lookahead: float = 60.0
    same_dir_frac: float = 0.67  # fraction of same-direction cars (the rest are oncoming)
    spawn_clear_ahead: float = 80.0  # clear zone ahead of and behind the ego car (same-direction lanes)
    spawn_clear_behind: float = 40.0
    min_spacing: float = 40.0  # minimum spacing between NPCs in the same lane


@dataclass
class Npc:
    id: int
    s: float  # position along the course (center line)
    d: float  # lane center lateral position
    direction: int  # +1 same direction, -1 oncoming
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
        # Curve speed limit table (2 m grid, minimum within the look-ahead window)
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
        """IDM car following. ego_v_along: ego speed along the course direction (negative when reversing / wrong way)."""
        p, L = self.p, self.course.length
        lay = self.course.layout
        # Group by (direction, lane), sort along the direction of travel; the ego car counts as one if it straddles that lane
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
        """Same-direction NPC directly ahead of the ego car (lateral overlap): returns distance (rear to front), speed, TTC."""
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
