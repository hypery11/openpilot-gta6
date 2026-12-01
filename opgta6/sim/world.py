"""Simulated world: ego car, NPCs, camera lag, collisions and per-tick ground truth (deterministic; the caller advances time)."""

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
    start_lane: int = 0  # 0 = rightmost lane
    start_speed: float = 0.0
    camera: str = "chase"  # determines camera yaw lag (chase has it, hood doesn't)
    look_max_deg: float = 90.0  # how far the camera turns with the right stick fully pushed (for latency tests)
    look_tau_s: float = 0.08
    look_return_tau_s: float = 0.35
    auto_reset: bool = False  # automatically return to the right lane after a collision or being off road too long
    reset_offroad_s: float = 3.0
    # Static obstacles (concrete blocks; not recognized by YOLO): (m ahead of the start, lateral m from the starting lane center (left positive), length, width, height). For stuck-recovery tests
    blocks: tuple = ()
    moving_speed: float = 1.0  # speed threshold for "moving" when collecting lateral error stats


def obb_overlap(ax, ay, apsi, al, aw, bx, by, bpsi, bl, bw):
    """Whether two oriented rectangles (center, heading, length, width) overlap. Returns (overlap, normal x, y (pointing from b to a), depth)."""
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
        self.blocks = []  # (x, y, psi, length, width, height)
        for ds, dd, bl, bw, bh in self.cfg.blocks:
            bx, by, bpsi = self.course.pose(self.cfg.start_s + ds, lay.lane_center(self.cfg.start_lane, 1) + dd)
            self.blocks.append((bx, by, bpsi, bl, bw, bh))
        self._update_gt()

    # ---------------- reset ----------------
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

    # ---------------- stepping ----------------
    def step_pad(self, dt: float, pad: Pad) -> None:
        self.step(dt, pad.lx / STICK_MAX, pad.r2 / 255.0, pad.l2 / 255.0, pad.rx / STICK_MAX, pad)

    def step(self, dt: float, stick: float, r2: float, l2: float, rx: float = 0.0, pad: Pad | None = None) -> None:
        """Advance dt seconds; inputs are the values the game "actually receives" (the caller handles input delay)."""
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
        # Camera: chase camera yaw lags half a beat; right stick looks aside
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
        """Static obstacles: push the ego car out and remove the velocity component toward the obstacle (no bounce). The first contact counts as one collision."""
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
            # Push the ego car out and remove the velocity component toward the NPC (restitution 0.2)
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

    # ---------------- ground truth ----------------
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
        """Lateral offset of the ego center from "our rightmost lane center" (m, left positive)."""
        return self.d - self.course.layout.right_lane_center

    @property
    def heading_err(self) -> float:
        """Road direction relative to the car heading (rad, left positive; same sign as Plan.heading_err_rad)."""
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
        """Ground truth for the current state (the real-time simulator sends it every physics tick as one JSON line to UDP 127.0.0.1:47003).

        Time: t_ns = time.monotonic_ns() of this state; sim_t = simulated seconds; tick = physics step count;
              game_frame = which frame the game rendered this state as (null for other ticks); then t_ns == the frame's t_source_ns.
        Ego (body geometric center): x, y (m, world coordinates x east y north), yaw (rad, counterclockwise positive), v (m/s, forward speed, negative when reversing),
              a_long, a_lat (m/s², left positive), yaw_rate (rad/s, left positive), curvature (actual path curvature 1/m, left positive),
              steer_wheel_deg (wheel angle, left positive), steer_state (smoothed stick -1..1, + = right), gear (D/R),
              understeer (demand beyond the lateral cap, m/s²).
        Route: s_m (position along the center line, 0..course length), lap, progress_m (= lap·length + s), odometer_m (total distance driven),
              d_m (relative to the double-yellow center line, left positive), lat_offset_m (relative to our rightmost lane center, left positive; |e| < 1.75 within the lane),
              heading_err_rad (road direction − car heading, left positive; same sign as Plan.heading_err_rad),
              road_curvature (road curvature here, left positive), lane (0 right lane, 1 left lane, -1 oncoming, null outside the edge lines).
              Note Plan.lateral_offset_m (lane center relative to the ego car) = −lat_offset_m.
        Events: offroad (body center off the asphalt, |d| > 7.5 m), wrong_side (d > 0), collision (contact with an NPC this tick),
              collisions / offroad_s (cumulative), events (happened this tick: offroad_enter, offroad_exit, collision:npcN, lap, reset).
        Lead car: lead = {id, dist_m (rear to front), v, rel_v, ttc_s (null if not closing)} or null.
        Input: pad = values the game actually receives during [t_ns, t_ns + dt) (input delay included) {lx, rx, r2, l2}; cam_yaw = chase camera yaw.
        The real-time simulator adds bridge = {ap, override, watchdog, estop} (arbitration state, not delayed).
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

    # ---------------- rendering ----------------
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
    """Whole-run statistics (summary printed at the end)."""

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
            "==== opgta6.sim summary ====",
            f"time {s['duration_s']:.1f} s | distance {s['distance_m']:.1f} m (progress along course {s['progress_m']:.1f} m)",
            f"avg speed {s['avg_speed_mps']:.2f} m/s ({s['avg_speed_mps'] * 3.6:.1f} km/h) | max {s['max_speed_mps']:.2f} m/s",
            f"lateral error (vs right lane center, while v > {self.moving_speed:g} m/s): mean |e| {mean} m | RMS {rms} m | max |e| {s['max_abs_lat_m']:.3f} m",
            f"off road {s['offroad_s']:.2f} s | wrong side {s['wrong_side_s']:.2f} s | collisions {s['collisions']}",
        ]
        if s["ap_output_s"] > 0:
            am = "—" if s["ap_mean_abs_lat_m"] is None else f"{s['ap_mean_abs_lat_m']:.3f}"
            lines.append(f"autopilot output {s['ap_output_s']:.1f} s | during it mean |e| {am} m, max {s['ap_max_abs_lat_m']:.3f} m")
        if extra:
            lines.append(" | ".join(f"{k} {v}" for k, v in extra.items()))
        return "\n".join(lines)
