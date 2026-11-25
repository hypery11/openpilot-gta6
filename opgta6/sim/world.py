"""模擬世界：自車、NPC、鏡頭延遲、碰撞與每個 tick 的真值（決定性，由呼叫者推進時間）。"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from ..protocol import STICK_MAX, Pad
from .camera import CameraSpec
from .course import DEFAULT_START_S, Course, wrap_angle
from .npc import NpcParams, NpcTraffic
from .render import CarView, RenderView
from .vehicle import GEAR_DRIVE, Vehicle, VehicleParams


@dataclass
class WorldConfig:
    seed: int = 0
    npc_count: int = 6
    start_s: float = DEFAULT_START_S
    start_lane: int = 0  # 0 = 最右車道
    start_speed: float = 0.0
    camera: str = "chase"  # 決定鏡頭偏航延遲（chase 有、hood 無）
    look_max_deg: float = 90.0  # 右搖桿推滿時鏡頭轉多少（延遲測試用）
    look_tau_s: float = 0.08
    look_return_tau_s: float = 0.35
    auto_reset: bool = False  # 碰撞或路外太久時自動回到右車道
    reset_offroad_s: float = 3.0
    # 靜止障礙物（水泥墩；YOLO 認不得）：(起點前方 m, 相對起始車道中心的橫向 m（左正）, 長, 寬, 高)。測卡住脫困用
    blocks: tuple = ()
    moving_speed: float = 1.0  # 統計橫向誤差時「行駛中」的速度門檻


def obb_overlap(ax, ay, apsi, al, aw, bx, by, bpsi, bl, bw):
    """兩個有向矩形（中心、航向、長、寬）是否重疊。回傳 (重疊, 法向量 x, y（由 b 指向 a）, 深度)。"""
    axes = [(math.cos(apsi), math.sin(apsi)), (-math.sin(apsi), math.cos(apsi)), (math.cos(bpsi), math.sin(bpsi)), (-math.sin(bpsi), math.cos(bpsi))]
    dx, dy = ax - bx, ay - by
    best = None
    fa, la = axes[0], axes[1]
    fb, lb = axes[2], axes[3]
    for nx, ny in axes:
        ra = 0.5 * al * abs(fa[0] * nx + fa[1] * ny) + 0.5 * aw * abs(la[0] * nx + la[1] * ny)
        rb = 0.5 * bl * abs(fb[0] * nx + fb[1] * ny) + 0.5 * bw * abs(lb[0] * nx + lb[1] * ny)
        dist = dx * nx + dy * ny
        overlap = ra + rb - abs(dist)
        if overlap <= 0:
            return False, 0.0, 0.0, 0.0
        if best is None or overlap < best[0]:
            sgn = 1.0 if dist >= 0 else -1.0
            best = (overlap, sgn * nx, sgn * ny)
    return True, best[1], best[2], best[0]


class SimWorld:
    def __init__(
        self,
        course: Course | None = None,
        vehicle: VehicleParams | None = None,
        config: WorldConfig | None = None,
        npc_params: NpcParams | None = None,
    ) -> None:
        self.course = course or Course.default()
        self.cfg = config or WorldConfig()
        self.vp = vehicle or VehicleParams()
        self.ego = Vehicle(self.vp)
        self.cam_spec = CameraSpec.by_name(self.cfg.camera, self.vp.length)
        self.rng = np.random.default_rng(self.cfg.seed)
        self.t = 0.0
        self.tick = 0
        self.reset_ego(self.cfg.start_s, self.cfg.start_lane, self.cfg.start_speed)
        self.traffic = NpcTraffic(self.course, self.cfg.npc_count, self.rng, self.s, npc_params) if self.cfg.npc_count > 0 else None
        self.lap = 0
        self.odometer = 0.0
        self.collisions = 0
        self.offroad_time = 0.0
        self._offroad_run = 0.0
        self._contacts: set[int] = set()
        self._block_contacts: set[int] = set()
        self.events: list[str] = []
        self.pad_eff = Pad()
        lay = self.course.layout
        self.blocks = []  # (x, y, psi, 長, 寬, 高)
        for ds, dd, bl, bw, bh in self.cfg.blocks:
            bx, by, bpsi = self.course.pose(self.cfg.start_s + ds, lay.lane_center(self.cfg.start_lane, 1) + dd)
            self.blocks.append((bx, by, bpsi, bl, bw, bh))
        self._update_gt()

    # ---------------- 重設 ----------------
    def reset_ego(self, s: float, lane: int = 0, v: float = 0.0) -> None:
        lay = self.course.layout
        x, y, psi = self.course.pose(s, lay.lane_center(lane, 1))
        self.ego.set_center_pose(x, y, psi, v)
        self.s = self.course.wrap_s(s)
        self.d = lay.lane_center(lane, 1)
        self.cam_yaw = psi
        self.look = 0.0
        self.offroad = False
        self._offroad_run = 0.0

    # ---------------- 推進 ----------------
    def step_pad(self, dt: float, pad: Pad) -> None:
        self.step(dt, pad.lx / STICK_MAX, pad.r2 / 255.0, pad.l2 / 255.0, pad.rx / STICK_MAX, pad)

    def step(self, dt: float, stick: float, r2: float, l2: float, rx: float = 0.0, pad: Pad | None = None) -> None:
        """前進 dt 秒；輸入是遊戲「實際收到」的值（輸入延遲由呼叫者處理）。"""
        self.events = []
        self.pad_eff = pad if pad is not None else Pad(lx=int(stick * STICK_MAX), r2=int(r2 * 255), l2=int(l2 * 255), rx=int(rx * STICK_MAX))
        ego = self.ego
        s_prev = self.s
        ego.step(dt, stick, r2, l2, self.offroad)
        es = ego.s
        self.odometer += abs(es.v) * dt
        # NPC
        if self.traffic is not None:
            v_along = es.v * math.cos(wrap_angle(es.psi - self.course.heading(self.s)))
            self.traffic.step(dt, self.s, self.d, v_along, self.vp.length)
            self._collide()
        if self.blocks:
            self._collide_blocks()
        # 鏡頭：追尾鏡頭偏航慢半拍；右搖桿看旁邊
        tau = self.cam_spec.yaw_tau_s
        if tau > 0:
            self.cam_yaw += wrap_angle(es.psi - self.cam_yaw) * (1.0 - math.exp(-dt / tau))
            self.cam_yaw = wrap_angle(self.cam_yaw)
        else:
            self.cam_yaw = es.psi
        target = -max(-1.0, min(1.0, rx)) * math.radians(self.cfg.look_max_deg)
        ltau = self.cfg.look_tau_s if abs(rx) > 0.05 else self.cfg.look_return_tau_s
        self.look += (target - self.look) * (1.0 - math.exp(-dt / ltau))
        self.t += dt
        self.tick += 1
        self._update_gt(s_prev)
        if self.offroad:
            self.offroad_time += dt
            self._offroad_run += dt
        else:
            self._offroad_run = 0.0
        if self.cfg.auto_reset and (self._offroad_run > self.cfg.reset_offroad_s or any(e.startswith("collision") for e in self.events)):
            self.reset_ego(self.s, 0, 0.0)
            self.events.append("reset")
            self._update_gt()

    def _collide_blocks(self) -> None:
        """靜止障礙物：把自車推出去、去掉朝障礙物的速度分量（沒有反彈）。第一次接觸算一次碰撞。"""
        es, vp = self.ego.s, self.vp
        for i, (bx, by, bpsi, bl, bw, _) in enumerate(self.blocks):
            cx, cy = self.ego.center()
            hit, nx, ny, depth = obb_overlap(cx, cy, es.psi, vp.length, vp.width, bx, by, bpsi, bl, bw)
            if not hit:
                self._block_contacts.discard(i)
                continue
            if i not in self._block_contacts:
                self._block_contacts.add(i)
                self.collisions += 1
                self.events.append(f"collision:block{i}")
            es.x += nx * depth
            es.y += ny * depth
            vx, vy = es.v * math.cos(es.psi), es.v * math.sin(es.psi)
            rel = vx * nx + vy * ny
            if rel < 0:
                vx, vy = vx - rel * nx, vy - rel * ny
                es.v = vx * math.cos(es.psi) + vy * math.sin(es.psi)

    def _collide(self) -> None:
        ego = self.ego
        es = ego.s
        cx, cy = ego.center()
        vp = self.vp
        contacts = set()
        for npc in self.traffic.npcs:
            if (npc.x - cx) ** 2 + (npc.y - cy) ** 2 > 64.0:
                continue
            hit, nx, ny, depth = obb_overlap(cx, cy, es.psi, vp.length, vp.width, npc.x, npc.y, npc.psi, self.traffic.p.length, self.traffic.p.width)
            if not hit:
                continue
            contacts.add(npc.id)
            if npc.id not in self._contacts:
                self.collisions += 1
                self.events.append(f"collision:npc{npc.id}")
            # 把自車推出去，並去掉朝 NPC 的速度分量（恢復係數 0.2）
            es.x += nx * depth
            es.y += ny * depth
            vx, vy = es.v * math.cos(es.psi), es.v * math.sin(es.psi)
            nvx, nvy = npc.v * math.cos(npc.psi), npc.v * math.sin(npc.psi)
            rel = (vx - nvx) * nx + (vy - nvy) * ny
            if rel < 0:
                vx -= 1.2 * rel * nx
                vy -= 1.2 * rel * ny
                es.v = vx * math.cos(es.psi) + vy * math.sin(es.psi)
        self._contacts = contacts

    # ---------------- 真值 ----------------
    def _update_gt(self, s_prev: float | None = None) -> None:
        cx, cy = self.ego.center()
        s, d = self.course.project(cx, cy, self.s)
        L = self.course.length
        if s_prev is not None:
            if s - s_prev < -0.5 * L:
                self.lap += 1
                self.events.append("lap")
            elif s - s_prev > 0.5 * L:
                self.lap -= 1
        self.s, self.d = s, d
        lay = self.course.layout
        was = self.offroad
        self.offroad = abs(d) > lay.paved_half_width
        if self.offroad and not was:
            self.events.append("offroad_enter")
        elif was and not self.offroad:
            self.events.append("offroad_exit")

    @property
    def lat_offset(self) -> float:
        """自車中心相對「我方最右車道中心」的橫向偏移（m，左正）。"""
        return self.d - self.course.layout.right_lane_center

    @property
    def heading_err(self) -> float:
        """道路方向相對車頭（rad，左正；與 Plan.heading_err_rad 同號）。"""
        return wrap_angle(self.course.heading(self.s) - self.ego.s.psi)

    def lane_index(self) -> int | None:
        lay = self.course.layout
        d = self.d
        if abs(d) > lay.half_width:
            return None
        if d >= 0:
            return -1
        return min(lay.lanes_per_dir - 1, int((d + lay.half_width) // lay.lane_width))

    def ground_truth(self, t_ns: int | None = None, game_frame: int | None = None) -> dict:
        """目前狀態的真值（即時模擬器每個物理 tick 以一行 JSON 送到 UDP 127.0.0.1:47003）。

        時間：t_ns = 這個狀態的 time.monotonic_ns()；sim_t = 模擬秒數；tick = 物理步數；
              game_frame = 這個狀態被遊戲渲染成第幾張影格（其餘 tick 為 null），此時 t_ns == 影格的 t_source_ns。
        自車（車身幾何中心）：x, y（m，世界座標 x 東 y 北）、yaw（rad，逆時針正）、v（m/s，前進速度，倒車為負）、
              a_long、a_lat（m/s²，左正）、yaw_rate（rad/s，左正）、curvature（實際行駛曲率 1/m，左正）、
              steer_wheel_deg（輪角，左正）、steer_state（平滑後搖桿 -1..1，+ = 右）、gear（D/R）、
              understeer（超出側向上限的需求 m/s²）。
        路線：s_m（沿中心線位置，0..賽道長）、lap、progress_m（= lap·長度 + s）、odometer_m（累計行駛距離）、
              d_m（相對中心線雙黃線，左正）、lat_offset_m（相對我方最右車道中心，左正；車道內 |e| < 1.75）、
              heading_err_rad（道路方向 − 車頭，左正；與 Plan.heading_err_rad 同號）、
              road_curvature（此處道路曲率，左正）、lane（0 右車道、1 左車道、-1 對向、null 邊線外）。
              注意 Plan.lateral_offset_m（車道中心相對自車）= −lat_offset_m。
        事件：offroad（車身中心出了柏油路面 |d| > 7.5 m）、wrong_side（d > 0）、collision（本 tick 與 NPC 接觸）、
              collisions／offroad_s（累計）、events（本 tick 發生：offroad_enter、offroad_exit、collision:npcN、lap、reset）。
        前車：lead = {id, dist_m（車尾到車頭）, v, rel_v, ttc_s（不接近則 null）} 或 null。
        輸入：pad = 遊戲在 [t_ns, t_ns + dt) 實際收到的值（已含輸入延遲）{lx, rx, r2, l2}；cam_yaw = 追尾鏡頭偏航。
        即時模擬器另加 bridge = {ap, override, watchdog, estop}（仲裁狀態，非延遲後）。
        """
        es = self.ego.s
        cx, cy = self.ego.center()
        lead = None
        if self.traffic is not None:
            lead = self.traffic.lead_for(self.s, self.d, es.v, self.vp.length)
        p = self.pad_eff
        return {
            "t_ns": t_ns,
            "sim_t": round(self.t, 6),
            "tick": self.tick,
            "game_frame": game_frame,
            "x": round(cx, 4),
            "y": round(cy, 4),
            "yaw": round(es.psi, 6),
            "v": round(es.v, 4),
            "a_long": round(es.a_long, 4),
            "a_lat": round(es.a_lat, 4),
            "yaw_rate": round(es.yaw_rate, 6),
            "curvature": round(es.kappa, 7),
            "steer_wheel_deg": round(math.degrees(es.delta), 4),
            "steer_state": round(es.steer, 5),
            "gear": "D" if es.gear == GEAR_DRIVE else "R",
            "understeer": round(es.understeer, 3),
            "s_m": round(self.s, 3),
            "lap": self.lap,
            "progress_m": round(self.lap * self.course.length + self.s, 3),
            "odometer_m": round(self.odometer, 3),
            "d_m": round(self.d, 4),
            "lat_offset_m": round(self.lat_offset, 4),
            "heading_err_rad": round(self.heading_err, 6),
            "road_curvature": round(self.course.curvature(self.s), 7),
            "lane": self.lane_index(),
            "offroad": self.offroad,
            "wrong_side": self.d > 0.0,
            "collision": bool(self._contacts or self._block_contacts),
            "collisions": self.collisions,
            "offroad_s": round(self.offroad_time, 3),
            "events": list(self.events),
            "lead": lead,
            "pad": {"lx": p.lx, "rx": p.rx, "r2": p.r2, "l2": p.l2},
            "cam_yaw": round(self.cam_yaw, 6),
        }

    # ---------------- 渲染 ----------------
    def render_view(self) -> RenderView:
        es = self.ego.s
        cx, cy = self.ego.center()
        vp = self.vp
        npcs = []
        if self.traffic is not None:
            np_ = self.traffic.p
            for n in self.traffic.npcs:
                npcs.append(CarView(n.x, n.y, n.psi, np_.length, np_.width, np_.height, n.color, n.braking))
        for bx, by, bpsi, bl, bw, bh in self.blocks:
            npcs.append(CarView(bx, by, bpsi, bl, bw, bh, (150, 150, 146), block=True))
        car = CarView(cx, cy, es.psi, vp.length, vp.width, vp.height, braking=es.braking)
        return RenderView(car=car, cam_yaw=self.cam_yaw, look=self.look, s_car=self.s, npcs=npcs)


class RunStats:
    """整段執行的統計（結束時印摘要）。"""

    def __init__(self, moving_speed: float = 1.0) -> None:
        self.moving_speed = moving_speed
        self.time = 0.0
        self.moving_time = 0.0
        self.sum_abs_lat = 0.0
        self.sum_sq_lat = 0.0
        self.max_abs_lat = 0.0
        self.max_speed = 0.0
        self.offroad_time = 0.0
        self.wrong_side_time = 0.0
        self.distance = 0.0
        self.collisions = 0
        self.laps = 0
        self.ap_time = 0.0
        self.ap_moving_time = 0.0
        self.ap_sum_abs_lat = 0.0
        self.ap_max_abs_lat = 0.0
        self.start_progress: float | None = None
        self.end_progress = 0.0

    def update(self, world: SimWorld, dt: float, ap_output: bool = False) -> None:
        es = world.ego.s
        v = abs(es.v)
        self.time += dt
        self.max_speed = max(self.max_speed, v)
        if v > self.moving_speed:
            e = abs(world.lat_offset)
            self.moving_time += dt
            self.sum_abs_lat += e * dt
            self.sum_sq_lat += e * e * dt
            self.max_abs_lat = max(self.max_abs_lat, e)
            if ap_output:
                self.ap_moving_time += dt
                self.ap_sum_abs_lat += e * dt
                self.ap_max_abs_lat = max(self.ap_max_abs_lat, e)
        if world.offroad:
            self.offroad_time += dt
        if world.d > 0:
            self.wrong_side_time += dt
        if ap_output:
            self.ap_time += dt
        self.distance = world.odometer
        self.collisions = world.collisions
        prog = world.lap * world.course.length + world.s
        if self.start_progress is None:
            self.start_progress = prog
        self.end_progress = prog

    def summary(self) -> dict:
        mt = max(self.moving_time, 1e-9)
        amt = max(self.ap_moving_time, 1e-9)
        return {
            "duration_s": round(self.time, 3),
            "distance_m": round(self.distance, 2),
            "progress_m": round(self.end_progress - (self.start_progress or 0.0), 2),
            "avg_speed_mps": round(self.distance / self.time, 3) if self.time > 0 else 0.0,
            "max_speed_mps": round(self.max_speed, 3),
            "moving_s": round(self.moving_time, 3),
            "mean_abs_lat_m": round(self.sum_abs_lat / mt, 4) if self.moving_time > 0 else None,
            "rms_lat_m": round(math.sqrt(self.sum_sq_lat / mt), 4) if self.moving_time > 0 else None,
            "max_abs_lat_m": round(self.max_abs_lat, 4),
            "offroad_s": round(self.offroad_time, 3),
            "wrong_side_s": round(self.wrong_side_time, 3),
            "collisions": self.collisions,
            "ap_output_s": round(self.ap_time, 3),
            "ap_mean_abs_lat_m": round(self.ap_sum_abs_lat / amt, 4) if self.ap_moving_time > 0 else None,
            "ap_max_abs_lat_m": round(self.ap_max_abs_lat, 4),
        }

    def format(self, extra: dict | None = None) -> str:
        s = self.summary()
        mean = "—" if s["mean_abs_lat_m"] is None else f"{s['mean_abs_lat_m']:.3f}"
        rms = "—" if s["rms_lat_m"] is None else f"{s['rms_lat_m']:.3f}"
        lines = [
            "==== opgta6.sim 結束摘要 ====",
            f"時間 {s['duration_s']:.1f} s｜行駛距離 {s['distance_m']:.1f} m（沿賽道前進 {s['progress_m']:.1f} m）",
            f"平均速度 {s['avg_speed_mps']:.2f} m/s（{s['avg_speed_mps'] * 3.6:.1f} km/h）｜最高 {s['max_speed_mps']:.2f} m/s",
            f"橫向誤差（相對右車道中心，v > {self.moving_speed:g} m/s 時）：平均 |e| {mean} m｜RMS {rms} m｜最大 |e| {s['max_abs_lat_m']:.3f} m",
            f"路外 {s['offroad_s']:.2f} s｜逆向車道 {s['wrong_side_s']:.2f} s｜碰撞 {s['collisions']} 次",
        ]
        if s["ap_output_s"] > 0:
            am = "—" if s["ap_mean_abs_lat_m"] is None else f"{s['ap_mean_abs_lat_m']:.3f}"
            lines.append(f"自動駕駛輸出 {s['ap_output_s']:.1f} s｜其間平均 |e| {am} m、最大 {s['ap_max_abs_lat_m']:.3f} m")
        if extra:
            lines.append("｜".join(f"{k} {v}" for k, v in extra.items()))
        return "\n".join(lines)
