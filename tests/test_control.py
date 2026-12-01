import math
from collections import deque

import numpy as np

from opgta6.control.lateral import (
    LateralConfig,
    LateralController,
    lane_to_path,
    path_curvature_at,
    path_point_at_arclength,
)
from opgta6.control.longitudinal import LongitudinalConfig, LongitudinalController
from opgta6.control.mixer import command_flags, make_pad
from opgta6.control.state import Engagement, State
from opgta6.control.vehicle import GainTable, gta_speed_factor, proxy_gain
from opgta6.protocol import CMD_AUTOPILOT, TEL_OVERRIDE, TEL_SESSION, Pad, Telemetry


def test_proxy_gain_matches_report_numbers():
    assert abs(gta_speed_factor(10) - 0.8946) < 1e-3
    assert abs(gta_speed_factor(20) - 0.4095) < 1e-3
    assert abs(gta_speed_factor(30) - 0.2406) < 1e-3
    g = GainTable()
    assert abs(g(10) - proxy_gain(10)) < 1e-3
    assert g(100) == g.g[-1]


def test_path_helpers():
    p = np.array([[0, 0], [10, 0], [20, 0]], float)
    assert path_point_at_arclength(p, 5) == (5.0, 0.0)
    x, y = path_point_at_arclength(p, 30)  # extrapolation
    assert abs(x - 30) < 1e-9 and abs(y) < 1e-9
    r = 50.0
    th = np.linspace(0, 1.0, 50)
    arc = np.stack([r * np.sin(th), r - r * np.cos(th)], 1)  # left-turn arc
    assert abs(path_curvature_at(arc, 20) - 1 / r) < 2e-3
    lp = lane_to_path(1.0, 0.0, 0.0)
    assert np.allclose(lp[:, 1], 1.0)


def test_lateral_signs_and_limits():
    c = LateralController(LateralConfig(stick_slew_per_s=1e9, max_lat_jerk=1e9))
    k, mode = c.target_curvature(10.0, path_xy=np.array([[0, 0], [50, 0]], float))
    assert mode == "path" and abs(k) < 1e-6
    k, mode = c.target_curvature(10.0, heading_err=math.radians(10))
    assert mode == "heading" and k > 0
    u = c.update(10.0, 1 / 60, k)
    assert u < 0, "left-turn curvature must map to stick left (negative)"
    c.reset()
    u = c.update(30.0, 1 / 60, 0.2)  # high speed with large curvature gets limited by lateral acceleration
    assert abs(c.debug.k_cmd - c.cfg.max_lat_accel / 900) < 1e-9
    c2 = LateralController(LateralConfig())
    u1 = c2.update(10.0, 1 / 60, -0.2)  # slew-rate limit: at most 3/60 per tick
    assert abs(u1) <= 3.0 / 60 + 1e-9


def test_sigma_delta_average():
    c = LateralController(LateralConfig(dither=True, stick_slew_per_s=1e9, max_lat_jerk=1e9))
    target = 0.0123
    outs = [c._sigma_delta(target) for _ in range(600)]
    assert abs(np.mean(outs) - target) < 1e-3
    assert all(abs(o / (1 / 127) - round(o / (1 / 127))) < 1e-6 for o in outs)


class MiniPlant:
    """GTA proxy vehicle for tests: input delay + first-order smoothing + speed-dependent steering falloff + kinematic bicycle model."""

    def __init__(self, v=15.0, input_delay=0.10, tau=0.22, dt=1 / 240):
        self.x = self.y = self.psi = 0.0
        self.v = v
        self.dt = dt
        self.u_smooth = 0.0
        self.tau = tau
        self.queue = deque([0.0] * int(round(input_delay / dt)))

    def step(self, u_cmd):
        self.queue.append(u_cmd)
        u = self.queue.popleft()
        self.u_smooth += (u - self.u_smooth) * self.dt / self.tau
        delta = -self.u_smooth * gta_speed_factor(self.v) * math.radians(40)  # stick right = right turn (negative curvature)
        self.psi += self.v / 2.7 * math.tan(delta) * self.dt
        self.x += self.v * math.cos(self.psi) * self.dt
        self.y += self.v * math.sin(self.psi) * self.dt


def make_road():
    # 100 m straight -> 90° left turn of radius 80 m -> straight -> right turn of radius 60 m
    pts = [(x, 0.0) for x in np.arange(0, 100, 0.5)]
    for th in np.linspace(0, math.pi / 2, 300):
        pts.append((100 + 80 * math.sin(th), 80 - 80 * math.cos(th)))
    x0, y0 = pts[-1]
    for s in np.arange(0.5, 80, 0.5):
        pts.append((x0, y0 + s))
    x1, y1 = pts[-1]
    for th in np.linspace(0, math.pi / 2, 250):
        pts.append((x1 + 60 - 60 * math.cos(th), y1 + 60 * math.sin(th)))
    x2, y2 = pts[-1]
    for s in np.arange(0.5, 200, 0.5):
        pts.append((x2 + s, y2))
    return np.array(pts)


def ego_path(road, x, y, psi, ahead=70.0):
    d = np.hypot(road[:, 0] - x, road[:, 1] - y)
    i = int(np.argmin(d))
    seg = road[i : i + int(ahead / 0.5)]
    dx, dy = seg[:, 0] - x, seg[:, 1] - y
    c, s = math.cos(psi), math.sin(psi)
    return np.stack([c * dx + s * dy, -s * dx + c * dy], 1), d[i]


def run_closed_loop(v, t_la, comp=True, theta_vid=0.07, proc=0.03, input_delay=0.10, seconds=40.0):
    """Closed loop with ideal perception (no noise) but delay: the frame is taken at game time t_g, decoded at t_g+θ_vid, and handed to control after proc."""
    road = make_road()
    plant = MiniPlant(v=v, input_delay=input_delay)
    cfg = LateralConfig(
        t_lookahead_s=t_la, theta_loop_s=input_delay + theta_vid, theta_cmd_s=input_delay, compensate_lag=comp
    )
    ctl = LateralController(cfg)
    hist = deque()
    errs = []
    path, t_cap, u = None, None, 0.0
    t = next_percep = next_ctl = 0.0
    age = theta_vid + proc
    while t < seconds:
        hist.append((t, plant.x, plant.y, plant.psi))
        while len(hist) > 1 and hist[1][0] <= t - age:
            hist.popleft()
        if t >= next_percep:  # 20 Hz perception
            _, ox, oy, opsi = hist[0]
            path, _ = ego_path(road, ox, oy, opsi)
            t_cap = t - proc
            next_percep += 0.05
        if t >= next_ctl:  # 60 Hz control
            k, _ = ctl.target_curvature(v, path_xy=path, t_now_s=t, t_capture_s=t_cap)
            u = ctl.update(v, 1 / 60, k, t_now_s=t)
            next_ctl += 1 / 60
        plant.step(u)
        _, e = ego_path(road, plant.x, plant.y, plant.psi)
        if t > 3.0:
            errs.append(e)
        t += plant.dt
        if plant.x > road[-1, 0] - 80:
            break
    return float(np.sqrt(np.mean(np.square(errs)))), float(np.max(errs))


def test_closed_loop_tracking_with_delay():
    # curve radius 60–80 m; the longitudinal planner keeps speed at sqrt(2.5/κ) ≈ 12–14 m/s, so test 10 and 13 m/s here
    for v in (10.0, 13.0):
        rms, mx = run_closed_loop(v, t_la=0.9)
        assert rms < 0.35, f"v={v}: RMS lateral error {rms:.2f} m too large"
        assert mx < 0.9, f"v={v}: max lateral error {mx:.2f} m too large"


def test_lag_compensation_helps():
    rms_comp, _ = run_closed_loop(13.0, t_la=0.8, comp=True)
    rms_plain, _ = run_closed_loop(13.0, t_la=0.8, comp=False)
    assert rms_comp < rms_plain


def test_short_lookahead_without_compensation_is_unstable():
    rms_short, _ = run_closed_loop(13.0, t_la=0.6, comp=False)
    rms_ok, _ = run_closed_loop(13.0, t_la=0.9, comp=True)
    assert rms_short > 3 * rms_ok


def test_longitudinal_launch_and_stop():
    c = LongitudinalController(LongitudinalConfig())
    v, dt = 0.0, 1 / 60
    thr_hist = []
    for i in range(600):  # 10 seconds: launch to cruise
        vt, _ = c.target_speed(v_est=v)
        thr, brk = c.update(dt, v, vt)
        assert not (thr > 0 and brk > 0)
        if i < 50:
            assert thr <= 0.4 + 1e-9, "throttle is limited during the first second of a launch"
        v += (thr * 4.0 - brk * 8.0 - 0.3 - 0.0005 * v * v) * dt
        v = max(v, 0.0)
        thr_hist.append(thr)
    assert v > 8.0
    # stop requested: brake first, release L2 near standstill (no reversing)
    for _ in range(600):
        thr, brk = c.update(dt, v, 0.0)
        v = max(0.0, v + (thr * 4.0 - brk * 8.0 - 0.3) * dt)
    assert v < 0.5
    thr, brk = c.update(dt, 0.2, 0.0)
    assert brk == 0.0 and thr == 0.0, "must not press L2 at standstill (it becomes reverse)"


def test_pedal_switch_hold():
    c = LongitudinalController()
    c.update(1 / 60, 10.0, 15.0)  # throttle
    thr, brk = c.update(1 / 60, 10.0, 0.0)  # large deceleration requested -> switching pedals must hold first
    assert thr == 0.0 and brk == 0.0
    for _ in range(10):
        thr, brk = c.update(1 / 60, 10.0, 0.0)
    assert brk > 0.0


def test_emergency_brake():
    c = LongitudinalController()
    c.update(1 / 60, 10.0, 15.0)
    thr, brk = c.update(1 / 60, 10.0, 15.0, emergency=True)
    # during the pedal-switch hold it may be 0, but never throttle
    assert thr == 0.0
    for _ in range(10):
        thr, brk = c.update(1 / 60, 10.0, 15.0, emergency=True)
    assert brk == 1.0


def _telem(flags=TEL_SESSION, human=None):
    return Telemetry(flags, 1, 0, 0, 0, human or Pad(), Pad(), 0, 0, 1280, 720, 60.0)


def test_engagement_flow():
    e = Engagement()
    kw = dict(frame_age_s=0.03, plan_valid=True, plan_confidence=0.9, telem_age_s=0.01)
    o = e.update(0.0, telem=None, **kw)
    assert o.state == State.DISABLED
    e.request_engage()
    o = e.update(0.0, telem=None, **kw)
    assert o.state == State.DISABLED and any("bridge" in a for a in o.alerts)
    e.request_engage()
    o = e.update(0.1, telem=_telem(), **kw)
    assert o.state == State.ENABLED and o.lat_active
    o = e.update(0.2, telem=_telem(TEL_SESSION | TEL_OVERRIDE, Pad(lx=20000)), **kw)
    assert o.state == State.OVERRIDING and not o.lat_active
    o = e.update(0.3, telem=_telem(), **kw)
    assert o.state == State.ENABLED
    o = e.update(0.4, telem=_telem(), **{**kw, "frame_age_s": 1.0})
    assert o.state == State.SOFT_DISABLING and o.soft_brake
    o = e.update(0.5, telem=_telem(), **kw)
    assert o.state == State.ENABLED  # perception recovered
    o = e.update(0.6, telem=_telem(TEL_SESSION | TEL_OVERRIDE, Pad(l2=200)), **kw)
    assert o.state == State.DISABLED and "brake" in e.last_reason


def test_mixer():
    p = make_pad(0.5, 0.3, 0.0)
    assert p.lx == 16384 and p.r2 == 76 and p.l2 == 0 and p.buttons == 0
    p = make_pad(-1.0, 0.5, 0.5)
    assert p.r2 == 0 and p.l2 == 128
    assert command_flags(True) == CMD_AUTOPILOT


def test_inverse_steer_curve_skips_deadzone_and_interpolates():
    from opgta6.control.lateral import LateralConfig, LateralController

    c = LateralController(LateralConfig(steer_curve=[[0.1, 0.0], [0.3, 0.06], [0.5, 0.2], [0.7, 0.45], [1.0, 1.0]]))
    assert c.inverse_curve(0.0) == 0.0
    # even a tiny effect must skip the deadzone (never outputs an ineffective stick value < 0.1)
    assert 0.1 < c.inverse_curve(0.001) < 0.11
    assert abs(c.inverse_curve(0.06) - 0.3) < 1e-9
    assert abs(c.inverse_curve(-0.2) + 0.5) < 1e-9
    assert abs(c.inverse_curve(0.325) - 0.6) < 1e-9
    assert c.inverse_curve(5.0) == 1.0  # beyond full lock -> 1
