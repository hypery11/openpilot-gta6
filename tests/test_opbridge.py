"""opbridge: geometry and masking of frames placed into openpilot buffers, and the actuators mapping."""

from pathlib import Path

import numpy as np
import pytest

from opbridge.actuators import ActuatorConfig, ActuatorMapper, PedalConfig
from opbridge.frames import FramePacker, nv12_info


def test_nv12_info_matches_openpilot_1928x1208():
    # values come from the compile_warp arguments used when building openpilot: --frame 1928,1208,2048,1216,608,4804608
    stride, yh, uvh, size = nv12_info(1928, 1208)
    assert (stride, yh, uvh, size) == (2048, 1216, 608, 4804608)


def test_pack_places_frame_centered_and_masks_band():
    w, h = 1920, 1080
    y = np.tile(np.arange(w, dtype=np.uint16) % 200 + 20, (h, 1)).astype(np.uint8)
    y[0, 0] = 250
    uv = np.full((h // 2, w), 77, np.uint8)
    nv12 = np.vstack([y, uv])
    fp = FramePacker(mask=(0.36, 0.48, 0.64, 0.58))
    buf = np.frombuffer(fp.pack(nv12), np.uint8)
    Y = buf[: fp.stride * fp.y_height].reshape(fp.y_height, fp.stride)
    UV = buf[fp.stride * fp.y_height: fp.stride * (fp.y_height + fp.uv_height)].reshape(fp.uv_height, fp.stride)
    assert (fp.ox, fp.oy) == (4, 64)
    assert Y[64, 4] == 250  # source top-left -> buffer (4, 64)
    assert Y[0, 0] == 16 and Y[63, 500] == 16  # top padding = black
    assert Y[64 + 300, 4 + 100] == y[300, 100]
    # mask: source (0.36..0.64, 0.48..0.58) -> Y filled with 110, UV with 128
    x0, y0, x1, y1 = fp.mask_px
    assert Y[64 + y0 + 5, 4 + x0 + 5] == 110 and Y[64 + y1 - 1, 4 + x1 - 1] == 110
    assert Y[64 + y0 - 1, 4 + x0 + 5] == y[y0 - 1, x0 + 5]  # untouched outside the mask
    assert UV[(64 + y0) // 2 + 2, 4 + x0 + 4] == 128 and UV[(64 + y0) // 2 - 1, 4 + x0 + 4] == 77
    # horizon conversion: y=315 at 1080p -> 379 in the buffer
    assert fp.src_to_dst(960, 315) == (964, 379)


def test_actuators_steer_sign_curve_and_slew():
    m = ActuatorMapper(ActuatorConfig(stick_slew_per_s=1000.0))
    assert m.steer(0.0, 10.0, 0.016) == 0.0
    right = m.steer(+0.01, 10.0, 0.016)
    assert right > 0  # openpilot curvature is positive for right turns -> stick right (positive)
    m2 = ActuatorMapper(ActuatorConfig(stick_slew_per_s=3.0))
    u = m2.steer(-0.2, 3.0, 0.016)  # sharp left bend, but at most 3 × 0.016 per tick
    assert -0.0481 <= u < 0


def test_pedals_mutually_exclusive_and_no_reverse_at_standstill():
    m = ActuatorMapper(ActuatorConfig(pedals=PedalConfig()))
    thr, brk = m.pedals(1.0, 10.0)
    assert thr > 0 and brk == 0
    thr, brk = m.pedals(-2.0, 10.0)
    assert thr == 0 and brk > 0
    assert m.pedals(-2.0, 0.2) == (0.0, 0.0)  # standstill: L2 would become reverse -> release
    assert m.pedals(0.0, 0.1) == (0.0, 0.0)  # stopped and not accelerating: no pedal at all
    thr, brk = m.pedals(0.05, 10.0)
    assert brk == 0 and abs(thr - (0.06 + 0.035 * 10.0 + 0.08 * 0.05)) < 1e-9  # cruise: holding throttle (scales with speed) + proportional acceleration


def test_imu_vectors_match_locationd_conventions():
    import math

    from opbridge.state import imu_sensor_vectors, rot_pitch

    def to_device(v):  # locationd's conversion
        return np.array([-v[2], -v[1], -v[0]])

    # stationary, level: device = [0, 0, -g]; gyro 0
    acc, gyr = imu_sensor_vectors(0.0, 0.0, 0.0, 0.0)
    assert np.allclose(to_device(acc), [0, 0, -9.81]) and np.allclose(gyr, 0)
    # left turn r=0.2 rad/s, v=10: specific force points left (y right -> negative), device z (down) angular rate negative
    acc, gyr = imu_sensor_vectors(0.0, 10.0, 0.2, 0.0)
    d = to_device(acc)
    assert math.isclose(d[1], -2.0) and math.isclose(to_device(gyr)[2], -0.2)
    # camera pitched down 9.3°: gravity component on device x = -g·sinθ (body x points forward and down)
    th = math.radians(9.3)
    acc, _ = imu_sensor_vectors(0.0, 0.0, 0.0, th)
    d = to_device(acc)
    assert math.isclose(d[0], -9.81 * math.sin(th), rel_tol=1e-9) and math.isclose(d[2], -9.81 * math.cos(th), rel_tol=1e-9)
    # body x axis has positive z (down) in road coordinates
    assert rot_pitch(th).T @ np.array([1.0, 0, 0]) @ np.array([0, 0, 1.0]) > 0


def test_motion_estimator_filters_speed_and_integrates():
    from opbridge.state import MotionEstimator

    me = MotionEstimator(median_n=3, max_accel=8.0)
    t = 0.0
    for _ in range(40):
        t += 0.05
        me.update(t, 10.0, 0.0)
    assert abs(me.m.v - 10.0) < 1e-6 and abs(me.m.a) < 0.05
    me.update(t + 0.05, 30.0, 0.0)  # single outlier: rejected by the median
    assert abs(me.m.v - 10.0) < 1e-6
    assert me.m.x > 15.0 and not me.stale(t + 0.1) and me.stale(t + 2.0)



def test_low_speed_lateral_gate():
    m = ActuatorMapper(ActuatorConfig(stick_slew_per_s=1000.0, lat_min_speed=6.0, lat_blend_mps=2.0))
    assert m.steer(0.02, 3.0, 0.01) == 0.0  # below 4 m/s: center the stick
    m.reset()
    half = m.steer(0.02, 5.0, 0.01)
    m.reset()
    full = m.steer(0.02, 7.0, 0.01)
    assert 0 < half < full


def test_motion_accel_uses_time_since_last_valid_speed():
    from opbridge.state import MotionEstimator

    me = MotionEstimator(median_n=1, max_accel=100.0, tau_a=0.0, a_limit=100.0)
    me.update(0.00, 5.0, 0.0)
    for k in range(1, 4):
        me.update(0.05 * k, None, None)  # three frames with failed optical flow
    me.update(0.20, 6.0, 0.0)  # +1 m/s over 0.2 s -> 5 m/s² (not the 20 you would get from 0.05 s)
    assert abs(me.m.a - 5.0) < 1e-6


def test_lane_heading_from_lines_and_edges():
    import math

    from opbridge.state import lane_heading_deg

    xs = list(np.linspace(0, 100, 33))
    straight = [0.0 * x - 1.8 for x in xs]
    right = [0.0 * x + 1.8 for x in xs]
    skew = [math.tan(math.radians(40)) * x for x in xs]  # car heading off by 40°
    lines = [straight, straight, right, right]
    h, src = lane_heading_deg([xs] * 4, lines, [0.1, 0.5, 0.4, 0.1], [], [], [], x0=9.6)
    assert src == "lane" and abs(h) < 1e-6
    h, src = lane_heading_deg([xs] * 4, [skew] * 4, [0.0, 0.3, 0.3, 0.0], [], [], [], x0=9.6)
    assert src == "lane" and abs(h - 40) < 1e-6
    # lane-line confidence too low -> road edges
    h, src = lane_heading_deg([xs] * 4, [skew] * 4, [0.0, 0.05, 0.05, 0.0], [xs, xs], [straight, right], [0.5, 0.6], x0=9.6)
    assert src == "edge" and abs(h) < 1e-6
    assert lane_heading_deg([xs] * 4, [skew] * 4, [0.0, 0.05, 0.05, 0.0], [xs], [skew], [3.0], x0=9.6) == (None, "none")


def test_launch_throttle_from_standstill():
    m = ActuatorMapper()
    thr, brk = m.pedals(1.0, 0.0)
    assert brk == 0 and thr >= 0.26  # at least launch_throttle when starting off
    thr2, _ = m.pedals(1.0, 5.0)
    assert thr2 < 0.26 + 0.2  # back to normal feedforward once moving


def test_gyro_from_camodo_matches_locationd_device_frame():
    import math

    from opbridge.state import gyro_from_camodo, rot_pitch

    rot = np.array([0.01, -0.02, 0.15])  # calib: turning right at 0.15 rad/s
    th = math.radians(9.3)
    gyr, yaw_left = gyro_from_camodo(rot, th)
    device = np.array([-gyr[2], -gyr[1], -gyr[0]])  # locationd's conversion
    assert np.allclose(device, rot_pitch(th) @ rot)  # = locationd's rot_device
    assert abs(yaw_left + 0.15) < 1e-12  # right turn -> left-positive yaw rate is negative


def test_speed_cross_check_replaces_flow_outliers():
    from opbridge.state import SpeedCrossCheck

    cc = SpeedCrossCheck()
    for _ in range(30):
        assert cc.check(10.0, 8.0) == 10.0  # consistent: learns a ratio of 0.8
    assert abs(cc.ratio() - 0.8) < 1e-9
    assert abs(cc.check(3.5, 8.0) - 10.0) < 1e-9  # optical flow drops to 3.5 -> use 8.0 / 0.8 instead
    assert cc.check(None, 8.0) == 10.0  # optical flow failed -> converted from odometry
    assert cc.check(10.5, None) == 10.5  # no odometry -> use optical flow as is


def test_mild_decel_keeps_partial_throttle():
    m = ActuatorMapper()
    thr, brk = m.pedals(-0.5, 8.0)  # mild deceleration: less throttle, but not released (engine braking is too strong)
    assert thr > 0 and brk == 0
    thr2, _ = m.pedals(0.0, 8.0)
    assert thr < thr2
    thr3, brk3 = m.pedals(-3.0, 8.0)  # beyond engine braking: press L2
    assert thr3 == 0 and brk3 > 0


def test_speed_tracker_converges_on_different_cars():
    from opbridge.actuators import SpeedTracker

    for gain, drag in ((6.0, 0.25), (12.0, 0.1), (5.0, 0.3)):  # normal, fast, heavy car (steady state needs R2 0.66)
        tr = SpeedTracker(throttle_max=0.8)
        v, dt = 0.0, 0.05
        vs = []
        for k in range(int(40 / dt)):
            # like openpilot cruise: the farther from the set speed, the larger the planned acceleration (max +2, min -1.5)
            a_tgt = max(-1.5, min(2.0, 0.6 * (10.0 - v)))
            thr, brk = tr.step(v, a_tgt, v, dt)
            a = gain * thr - drag * v - 0.3 - 6.0 * brk
            if v <= 0 and a < 0:
                a = 0.0
            v = max(0.0, v + a * dt)
            vs.append(v)
        assert abs(vs[-1] - 10.0) < 0.3, (gain, drag, vs[-1])
        assert max(vs) < 12.0, (gain, drag, max(vs))  # limited overshoot


def test_speed_tracker_brakes_when_far_too_fast_and_never_reverses():
    from opbridge.actuators import SpeedTracker

    tr = SpeedTracker()
    for _ in range(30):  # plan wants -2 m/s² for 1.5 s and the car does not slow -> reference speed falls behind -> press L2
        thr, brk = tr.step(10.0, -2.0, 10.0, 0.05)
    assert thr == 0 and brk > 0
    tr.reset()
    assert tr.step(0.0, -1.0, 0.2, 0.05) == (0.0, 0.0)
    tr.reset()
    thr, brk = tr.step(0.0, 1.0, 0.0, 0.05)  # starting off
    assert thr >= 0.26 and brk == 0


def test_virtual_camera_maps_ground_points():
    """A bright spot on a ground point in the source frame appears where the virtual camera projects it (ground homography is correct)."""
    from opbridge.frames import ChaseCam, VCamSpec, VirtualCamera

    vc = VirtualCamera(ChaseCam(), VCamSpec(x_m=1.0, height_m=2.2, pitch_deg=0.0), temporal=False)
    for gx, gy in ((25.0, 0.0), (30.0, 1.75), (45.0, -3.5)):
        us, vs = vc.ground_to_src(gx, gy)
        ud, vd = vc.ground_to_dst(gx, gy)
        nv12 = np.zeros((1620, 1920), np.uint8)
        nv12[1080:] = 128
        nv12[int(vs) - 3: int(vs) + 4, int(us) - 3: int(us) + 4] = 255
        buf = np.frombuffer(vc.pack(nv12), np.uint8)
        y = buf[: vc.stride * vc.y_height].reshape(vc.y_height, vc.stride)[:1208, :1928]
        ys, xs = np.nonzero(y > 128)
        assert len(xs) > 0
        assert abs(xs.mean() - ud) < 3 and abs(ys.mean() - vd) < 3


def test_virtual_camera_hides_ego_car():
    """Road surface hidden by our own car body in the chase camera is filled with grey; above the horizon is sky (not filled)."""
    from opbridge.frames import ChaseCam, VCamSpec, VirtualCamera

    vc = VirtualCamera(ChaseCam(), VCamSpec(x_m=1.0, height_m=2.2, pitch_deg=0.0), fill_y=70, temporal=False)
    nv12 = np.full((1620, 1920), 200, np.uint8)
    nv12[1080:] = 128
    buf = np.frombuffer(vc.pack(nv12), np.uint8)
    y = buf[: vc.stride * vc.y_height].reshape(vc.y_height, vc.stride)[:1208, :1928]
    ud, vd = vc.ground_to_dst(9.0, 0.0)  # 9 m ahead of the virtual camera: the chase camera sees our own roof there
    assert y[int(vd), int(ud)] == 70
    assert y[300, 964] == 200  # sky
    assert vc.ego_x_m == -1.0


def test_virtual_camera_ego_rect_replaces_boxes():
    """A measured ego-car box replaces the 3D boxes: road outside the box is visible (the boxes are conservative and hide 7-18 m ahead of the car), road inside is still filled with grey."""
    from opbridge.frames import ChaseCam, VCamSpec, VirtualCamera

    vc = VirtualCamera(ChaseCam(), VCamSpec(x_m=1.0, height_m=1.5, pitch_deg=0.0), temporal=False)
    far, near = vc.ground_to_dst(12.0, 0.0), vc.ground_to_dst(5.0, 0.0)
    assert vc.gfill_y[int(far[1]), int(far[0])] and vc.gfill_y[int(near[1]), int(near[0])]  # boxes: both points hidden
    assert vc.ground_to_src(12.0, 0.0)[1] < 0.5 * 1080 < vc.ground_to_src(5.0, 0.0)[1]
    assert vc.set_ego_rect((0.40, 0.50, 0.60, 0.86), background=False)
    assert vc.ego_rect == (0.40, 0.50, 0.60, 0.86) and vc.ego_rect_wanted == vc.ego_rect
    assert not vc.gfill_y[int(far[1]), int(far[0])]  # 12 m: above the top edge of the box -> real road
    assert vc.gfill_y[int(near[1]), int(near[0])]  # 5 m: inside the box -> hidden by the car body
    pitch = vc.src_pitch_deg
    assert vc.set_src_pitch(pitch + 1.0, background=False) and vc.ego_rect == (0.40, 0.50, 0.60, 0.86)  # changing pitch keeps the box
    assert vc.set_ego_rect(None, background=False) and vc.ego_rect is None and abs(vc.src_pitch_deg - pitch - 1.0) < 1e-9


def test_ego_finder_picks_own_car_and_rejects_outliers():
    from types import SimpleNamespace

    from opbridge.egocar import EgoCarFinder, EgoFinderConfig, pick_ego

    def det(name, conf, x0, y0, x1, y1):
        return SimpleNamespace(name=name, conf=conf, xyxy=np.array([x0 * 1920, y0 * 1080, x1 * 1920, y1 * 1080]))

    cfg = EgoFinderConfig()
    dets = [det("car", 0.9, 0.45, 0.40, 0.55, 0.50),  # lead car (box bottom near the horizon)
            det("truck", 0.6, 0.41, 0.52, 0.59, 0.83),  # our own car
            det("car", 0.8, 0.05, 0.55, 0.30, 0.95),  # adjacent lane
            det("person", 0.9, 0.48, 0.60, 0.52, 0.80)]
    r = pick_ego(dets, 1920, 1080, cfg)
    assert r is not None and abs(r[0] - 0.41) < 1e-6 and abs(r[3] - 0.83) < 1e-6
    assert pick_ego(dets[:1], 1920, 1080, cfg) is None
    f = EgoCarFinder(cfg, detector=object())
    for i in range(3):
        f.add(i * 0.5, (0.41, 0.52, 0.59, 0.83))
    assert f.estimate(1.0) is None  # not enough samples yet
    f.add(1.5, (0.20, 0.45, 0.62, 0.90))  # outlier (merged with the box of the car beside us)
    for i in range(4, 8):
        f.add(i * 0.5, (0.41, 0.52, 0.59, 0.83))
    e = f.estimate(4.0)
    assert e is not None and abs(e[0] - 0.39) < 1e-6 and abs(e[1] - 0.49) < 1e-6 and abs(e[3] - 0.85) < 1e-6
    assert f.estimate(40.0) is None  # too old
    assert f.changed(e, None) and not f.changed(e, e) and not f.changed(None, e)


def test_profiles_keep_gta_defaults():
    from opbridge import profiles

    env = profiles.get("gta").op_env()
    assert env["OPGTA6_PC_FOCAL"] == "1371.0" and env["OPGTA6_PITCH_DEG"] == "9.30"
    assert env["OPGTA6_RADAR_TO_CAMERA"] == "12.25" and env["OPGTA6_LEAD_MIN_X"] == "14.25"
    v = profiles.get("gta-vcam")
    assert v.op_env()["OPGTA6_PITCH_DEG"] == "0.00" and v.op_env()["OPGTA6_LEAD_MIN_X"] == "0.00"
    assert abs(v.ego_x_m() + 1.0) < 1e-9 and abs(profiles.get("gta").ego_x_m() - 9.6) < 1e-9
    assert profiles.get("simgta").sim_camera() == "chase:h=3.1,back=9.6,pitch=9.3,hfov=70,tau=0.1"


def test_sim_camera_override():
    from opgta6.sim.camera import CameraSpec

    s = CameraSpec.by_name("chase:h=3.1,back=9.6,pitch=9.3,hfov=70")
    assert (s.mode, s.height, s.forward, s.pitch_deg, s.hfov_deg) == ("chase", 3.1, -9.6, 9.3, 70.0)
    assert CameraSpec.by_name("hood").mode == "hood"


def test_virtual_camera_temporal_fill():
    """Road hidden by the car body: the first frame is filled by shifting the road ahead backwards (no grey patch left); later frames are filled from previous frames using ego motion."""
    from opbridge.frames import ChaseCam, VCamSpec, VirtualCamera

    nv12 = np.full((1620, 1920), 200, np.uint8)
    nv12[1080:] = 128

    def gray_in_fill(vc, buf):
        y = np.frombuffer(buf, np.uint8)[: vc.stride * vc.y_height].reshape(vc.y_height, vc.stride)[:1208, :1928]
        return int(np.sum(y[vc.gfill_y] == 70))

    vc = VirtualCamera(ChaseCam(), VCamSpec(x_m=1.0, height_m=1.5, pitch_deg=0.0), fill_y=70)
    n_fill = int(vc.gfill_y.sum())
    assert n_fill > 0
    assert gray_in_fill(vc, vc.pack(nv12, None)) < 0.01 * n_fill  # first frame: pre-filled
    for _ in range(10):  # drive forward 10 × 1 m: stays filled
        b = vc.pack(nv12, (1.0, 0.0))
    assert gray_in_fill(vc, b) < 0.01 * n_fill
    no = VirtualCamera(ChaseCam(), VCamSpec(x_m=1.0, height_m=1.5, pitch_deg=0.0), fill_y=70, temporal=False)
    for _ in range(3):
        b = no.pack(nv12, (1.0, 0.0))
    assert gray_in_fill(no, b) == n_fill  # temporal fill off: grey fill only


def test_aeb_estimates_gap_and_brakes_for_close_lead():
    from types import SimpleNamespace

    from opbridge.aeb import Aeb, AebConfig, Cam, obstacles

    def det(name, conf, x0, y0, x1, y1):
        return SimpleNamespace(name=name, conf=conf, xyxy=np.array([x0 * 1920, y0 * 1080, x1 * 1920, y1 * 1080]))

    cam = Cam(focal=0.5 * 1920 / np.tan(np.radians(35)), width=1920, height=1080, height_m=3.1, pitch_deg=6.5)
    ego = (0.39, 0.49, 0.61, 0.84)
    cfg = AebConfig()
    d_rear = cam.ground_dist(0.84 * 1080)
    assert 7.0 < d_rear < 9.0
    # distant car: bottom visible -> ground geometry, about 29 m
    far = obstacles([det("car", 0.8, 0.47, 0.40, 0.53, 0.45)], ego, cam, cfg)
    assert len(far) == 1 and far[0].how == "ground" and 25 < far[0].gap_m < 34
    # near car: bottom hidden by our roof -> width ratio; width = 0.5 × our car width -> about 2 × the rear distance -> very close
    w = 0.5 * (0.61 - 0.39)
    near = obstacles([det("car", 0.8, 0.5 - w / 2, 0.40, 0.5 + w / 2, 0.56)], ego, cam, cfg)
    assert len(near) == 1 and near[0].how == "width" and near[0].gap_m < 3.5
    # adjacent lane, our own car, a car alongside in the next lane (bottom visible but closer than our front) -> ignored
    assert obstacles([det("car", 0.8, 0.02, 0.45, 0.18, 0.60)], ego, cam, cfg) == []
    assert obstacles([det("truck", 0.7, 0.62, 0.48, 1.00, 0.99)], ego, cam, cfg) == []
    assert obstacles([det("car", 0.8, 0.59, 0.75, 1.00, 0.998)], ego, cam, cfg) == []  # right rear, box slightly overlaps ours
    assert obstacles([det("person", 0.4, 0.47, 0.57, 0.50, 0.64)], ego, cam, cfg) == []  # the player in our own rear window
    # pickup overtaking alongside in the left lane: box bottom hidden up to our roof height, but its center is outside our box -> not a hidden car straight ahead
    beside = obstacles([det("truck", 0.7, 0.15, 0.44, 0.38, 0.62)], ego, cam, cfg)
    assert all(o.how != "width" for o in beside)
    assert obstacles([det("car", 0.9, 0.40, 0.50, 0.60, 0.84)], ego, cam, cfg) == []
    # decision: near car -> brake; no L2 while stopped (GTA would reverse); hold for hold_s after the condition clears
    a = Aeb(cfg)
    a.observe(10.0, near)
    assert a.update(10.0, 5.0) == "brake" and a.pedals(0.5, 0.0, 5.0) == (0.0, cfg.brake)
    assert a.pedals(0.5, 0.0, 0.0) == (0.0, 0.0)
    a.observe(10.1, [])
    assert a.update(10.2, 5.0) == "brake" and a.update(11.0, 5.0) == ""
    a.observe(11.0, far)
    assert a.update(11.0, 4.0) == ""  # 29 m, 4 m/s -> no intervention
    assert a.update(11.0, 13.0) == "cut"  # 47 km/h: 29 m < 13 × 2.6 -> cut throttle
    assert a.update(13.0, 13.0) == ""  # detection too old (YOLO stalled) -> no intervention


def test_speed_filter_respects_pedal_physics():
    from opbridge.state import SpeedFilter, accel_bounds

    # optical flow says speed jumps up while braking (chase camera spring arm, textureless road) -> the estimate must not rise
    f = SpeedFilter(median_n=1, max_accel=8.0)
    f.update(12.0, 0.0)
    for i in range(1, 11):
        v = f.update(22.0, i * 0.05, accel_bounds(0.0, 0.3))
    assert v <= 12.0 + 0.3 * 0.5 + 1e-6
    # really braking: keeps up with deceleration (L2 0.3 limit is -6.25 m/s²; GTA actually about -4)
    for i in range(11, 41):
        v = f.update(4.0, i * 0.05, accel_bounds(0.0, 0.3))
    assert v < 4.5
    # throttle 0.3: up to 4 m/s², deceleration at most 1 (D317: at most 2 let half-speed flows drag the estimate 16.5 -> 7.7 m/s
    # in 4 s); light throttle 0.2: at most 2 (drag); pedals unknown (not driving) -> ±max_accel
    assert accel_bounds(0.3, 0.0) == (-1.0, 4.0)
    assert accel_bounds(0.2, 0.0) == (-2.0, 3.0)
    d = SpeedFilter(median_n=1, max_accel=8.0)
    d.update(16.5, 0.0)
    for i in range(1, 81):  # 4 s of flows at half the speed under throttle 0.5
        v = d.update(8.0, i * 0.05, accel_bounds(0.5, 0.0))
    assert v >= 16.5 - 1.0 * 4.0 - 1e-6
    # light braking while optical flow says speed drops to nothing instantly (measured 11.7 -> 0.8 km/h in 0.6 s) -> the estimate can only fall at the light-braking deceleration
    h = SpeedFilter(median_n=1, max_accel=8.0)
    h.update(3.25, 0.0)
    for i in range(1, 13):
        v = h.update(0.2, i * 0.05, accel_bounds(0.0, 0.13))
    assert v > 3.25 - 4.2 * 0.6 - 1e-6 and v > 0.6
    # hard braking (L2 0.7): at most -9, still keeps up
    assert accel_bounds(0.0, 0.7)[0] == -9.0
    g = SpeedFilter(median_n=1, max_accel=8.0)
    g.update(10.0, 0.0)
    assert abs(g.update(20.0, 0.1) - 10.8) < 1e-6


def test_virtual_camera_fill_fades_when_stopped_but_not_when_moving():
    """While stopped, ghosts in the fill area (e.g. a lead car that already drove off) fade to road color; while moving (fresh road keeps flowing into the fill) no fading."""
    from opbridge.frames import ChaseCam, VCamSpec, VirtualCamera

    def run(dx):
        vc = VirtualCamera(ChaseCam(pitch_deg=6.4), VCamSpec(x_m=1.0, height_m=1.5, pitch_deg=0.0),
                           ego_rect=(0.386, 0.494, 0.619, 0.836))
        nv12 = np.full((1620, 1920), 100, np.uint8)
        nv12[1080:] = 128
        vc.pack(nv12)
        x0, y0, x1, y1 = vc.roi
        cx = (x0 + x1) // 2
        vc.comp_y[y1 - 120:y1 - 40, cx - 100:cx + 100] = 230  # bright patch (ghost) inside the fill
        for _ in range(60):  # 3 s @ 20 Hz
            buf = np.frombuffer(vc.pack(nv12, (dx, 0.0)), np.uint8)
        y = buf[: vc.stride * vc.y_height].reshape(vc.y_height, vc.stride)
        return float(y[y1 - 80, cx]), float(y[vc.band[0] + 2, cx])

    still, road = run(0.0)
    assert abs(still - road) < 10, (still, road)  # ghost almost gone after 3 s
    moving, _ = run(0.0001)  # barely moving: fades the same way
    assert abs(moving - road) < 15
    fast, _ = run(0.5)  # 10 m/s: the fill holds freshly shifted-in road, no fading (the bright patch is pushed away; this checks the non-fading path)
    assert fast >= 95  # not pulled toward another color (the road itself is 100)


def test_speed_scale_calibrator_learns_from_route_distance():
    from opbridge.routeodo import CalibConfig, SpeedScaleCalibrator

    cal = SpeedScaleCalibrator(1.0, CalibConfig())
    v_true, t, dist = 13.0, 0.0, 3000.0
    scales = []
    for k in range(int(120 / 0.05)):  # 2 minutes, 20 Hz estimates, 2 Hz navigation distance (10 m steps)
        t = k * 0.05
        dist -= v_true * 0.05
        cal.add_est(t, v_true / 1.14 * cal.scale)  # optical flow underestimates by 14%, multiplied by the scale learned so far
        if k % 10 == 0:
            s = cal.add_gt(t, round(dist / 10.0) * 10.0)
            if s is not None:
                scales.append(s)
    assert len(scales) >= 6 and abs(cal.scale - 1.14) < 0.04, (scales, cal.scale)
    # navigation reroute (distance suddenly jumps 400 m): that window is discarded and the scale does not jump
    before = cal.scale
    for k in range(int(30 / 0.05)):
        t2 = t + k * 0.05
        dist -= v_true * 0.05
        cal.add_est(t2, v_true / 1.14 * cal.scale)
        if k % 10 == 0:
            cal.add_gt(t2, round((dist + (400 if k > 200 else 0)) / 10.0) * 10.0)
    assert abs(cal.scale - before) < 0.05
    # occasional OCR misreads (one in every 7 readings, 5 -> 9): that reading is dropped and learning still works
    cal2 = SpeedScaleCalibrator(1.0, CalibConfig())
    dist2 = 5000.0
    for k in range(int(120 / 0.05)):
        tt = k * 0.05
        dist2 -= v_true * 0.05
        cal2.add_est(tt, v_true / 1.14 * cal2.scale)
        if k % 10 == 0:
            reading = round(dist2 / 10.0) * 10.0
            if (k // 10) % 7 == 3:
                reading += 4000.0
            cal2.add_gt(tt, reading)
    assert abs(cal2.scale - 1.14) < 0.05, cal2.scale
    # stopped (estimated distance < 60 m): no update
    still = SpeedScaleCalibrator(1.0)
    for k in range(400):
        still.add_est(k * 0.05, 0.0)
        if k % 10 == 0:
            assert still.add_gt(k * 0.05, 2500.0) is None
    assert still.scale == 1.0


def test_turn_assist_approaches_then_follows_the_route_at_the_minimap_corner():
    import math

    import numpy as np

    from opbridge.navinstr import TurnInstr
    from opbridge.turnassist import TurnAssist, corner_ahead

    ta = TurnAssist()  # every distance sequence matches the speed (the filter rejects jumps inconsistent with speed)
    assert ta.update(0.0, TurnInstr("left", 120.0), 0.0, 11.0, True) == ""  # too far
    assert ta.update(5.0, TurnInstr("left", 65.0), 0.0, 11.0, True) == "approach" and ta.cruise_kph == 15.0
    # no turn signal while approaching (openpilot treats a turn signal as turn intent; in testing the model turned before the intersection and drove onto the sidewalk)
    assert ta.blinker is None
    # GPS 20 m, 18 m: not there yet (even if the corner is visible on the minimap)
    assert ta.update(9.0, TurnInstr("left", 20.0), 0.0, 10.0, True) == "approach"
    assert ta.update(9.5, TurnInstr("left", 18.0), 0.0, 4.0, True, corner_m=15.0) == "approach"
    # GPS 12 m but no left corner visible on the minimap (OCR misread?) -> do not turn
    assert ta.update(11.0, TurnInstr("left", 12.0), 0.0, 4.0, True, corner_m=None) == "approach"
    # GPS <= 12 m and a left corner on the minimap -> follow the route through the turn (openpilot disengages; only now is the turn signal on)
    assert ta.update(11.5, TurnInstr("left", 11.0), 0.0, 4.0, True, corner_m=12.0) == "manual"
    assert ta.blinker == "left" and ta.manual and ta.cruise_kph is None
    # left turn: heading (left positive) has turned 70°, route ahead is aligned, lanes visible -> cooldown
    assert ta.update(13.0, None, math.radians(70), 3.0, False, route_dir=4.0, lane_ok=True) == "cooldown"
    assert ta.blinker is None and not ta.manual
    assert ta.update(19.0, TurnInstr("right", 300.0), 0.0, 8.0, True) == ""  # cooldown over
    # GPS distance still large (OCR misread, or another bend comes first) -> no trigger even with a corner on the minimap
    tb = TurnAssist()
    tb.update(0.0, TurnInstr("right", 60.0), 0.0, 6.0, True)
    assert tb.update(1.0, TurnInstr("right", 55.0), 0.0, 6.0, True, corner_m=8.0) == "approach"
    # not engaged -> reset immediately
    ta3 = TurnAssist()
    ta3.update(0.0, TurnInstr("left", 40.0), 0.0, 6.0, True)
    assert ta3.update(1.0, TurnInstr("left", 34.0), 0.0, 6.0, False) == "" and ta3.blinker is None
    # instruction gone for too long -> give up; straight-ahead / keep-left instructions do not trigger
    ta4 = TurnAssist()
    ta4.update(0.0, TurnInstr("left", 60.0), 0.0, 6.0, True)
    assert ta4.update(5.0, None, 0.0, 6.0, True) == ""
    assert TurnAssist().update(0.0, TurnInstr("other", 10.0), 0.0, 5.0, True) == ""
    assert TurnAssist().update(0.0, TurnInstr("left", 10.0, "keep"), 0.0, 5.0, True) == ""
    # an occasional OCR misread (69 m read as 1 m) does not interrupt the approach; only two consecutive consistent jumps count as a new instruction
    ta6 = TurnAssist()
    ta6.update(0.0, TurnInstr("left", 69.0), 0.0, 8.0, True)
    assert ta6.phase == "approach"
    assert ta6.update(0.5, TurnInstr("left", 1.0), 0.0, 8.0, True, corner_m=None) == "approach" and ta6.dist > 50
    assert ta6.update(1.0, TurnInstr("left", 61.0), 0.0, 8.0, True) == "approach" and abs(ta6.dist - 61.0) < 1e-6
    # minimap corner: route goes straight 10 m then turns right -> right corner ≈ 10 m; left corner None
    xs = np.arange(0.0, 11.0, 1.0)
    route = np.vstack([np.stack([xs, np.zeros_like(xs)], axis=1), [[10.0, -1.0], [10.0, -2.0], [10.0, -3.0]]])
    cr = corner_ahead(route, "right")
    assert cr is not None and abs(cr - 10.0) < 0.01 and corner_ahead(route, "left") is None
    assert corner_ahead(route[:8], "right") is None  # the corner is still out of view


def test_keep_assist_changes_lanes_until_outermost():
    from opbridge.navinstr import TurnInstr
    from opbridge.turnassist import KeepAssist

    k = KeepAssist()
    keep_r = TurnInstr("right", 200.0, "keep")
    assert k.update(0.0, keep_r, 15.0, True, outer_gap=5.0, lc_state=0) == "signal" and k.blinker == "right"
    assert k.torque(0.2) < -1200 and k.torque(0.8) == 0  # light push to the right (negative), released after 0.5 s
    assert k.update(1.0, keep_r, 15.0, True, 5.0, lc_state=2) == "changing"
    assert k.update(5.0, keep_r, 15.0, True, 1.5, lc_state=0) == "settle" and k.changes == 1 and k.blinker is None
    assert k.update(8.5, keep_r, 15.0, True, 1.5, 0) == "hold"  # already in the outermost lane
    assert k.update(9.0, None, 15.0, True, 1.5, 0) == ""  # instruction ended
    # too slow (< 35 km/h) or too close -> no lane change; keep left -> push left (positive)
    k2 = KeepAssist()
    assert k2.update(0.0, TurnInstr("left", 200.0, "keep"), 8.0, True, 5.0, 0) == ""
    assert k2.update(1.0, TurnInstr("left", 200.0, "keep"), 12.0, True, 5.0, 0) == "signal" and k2.torque(1.1) > 1200
    assert KeepAssist().update(0.0, TurnInstr("right", 20.0, "keep"), 15.0, True, 5.0, 0) == ""
    assert KeepAssist().update(0.0, TurnInstr("right", 200.0, "turn"), 15.0, True, 5.0, 0) == ""  # an intersection turn is not handled here


def test_hud_digit_ocr_reads_all_labelled_samples():
    import cv2

    from conftest import require_file
    from opbridge import hudocr

    require_file(hudocr.DATA, "private HUD digit captures")
    require_file(hudocr.TEMPLATES, "HUD digit templates (python -m opbridge.hudocr build)")
    ok, n = hudocr.evaluate(verbose=False)
    assert n >= 30 and ok == n  # leave-one-out
    for p in sorted(hudocr.DATA.glob("*.png")):
        kind, label, _ = p.stem.split("_")
        r = hudocr.read_number(cv2.imread(str(p), cv2.IMREAD_GRAYSCALE), 200 if kind == "turn" else 215,
                               clean_edges=kind == "route")  # as routeodo.read_route_distance reads them
        assert r is not None and r[0] == label, (p.name, r)


def test_turn_assist_route_following_ends_when_openpilot_can_take_over():
    from opbridge.navinstr import TurnInstr
    from opbridge.turnassist import TurnAssist

    def to_manual(side: str, sign: float) -> TurnAssist:
        ta = TurnAssist()
        ta.update(0.0, TurnInstr(side, 40.0), 0.0, 5.0, True)
        ta.update(0.5, TurnInstr(side, 29.0), 0.0, 4.0, True)
        assert ta.update(6.0, TurnInstr(side, 11.0), 0.0, 3.5, True, corner_m=11.0) == "manual"
        return ta

    ta = to_manual("right", -1.0)
    # keeps turning even after openpilot disengages (engaged=False); target bearing back within ±12° and heading turned >= 35° -> turn complete
    assert ta.update(7.0, TurnInstr("right", 0.0), -0.5, 2.5, False, route_dir=40.0) == "manual"
    assert ta.update(7.6, TurnInstr("right", 0.0), -0.3, 2.5, False, route_dir=5.0) == "manual"  # not yet turned 35°
    assert ta.update(8.0, TurnInstr("right", 0.0), -1.2, 2.5, False, route_dir=10.0, lane_ok=True) == "cooldown"
    # turn complete but no lanes visible (middle of the intersection) -> keep following the route (exit); hand back only after lanes are visible for 1 s
    td = to_manual("right", -1.0)
    assert td.update(8.0, TurnInstr("right", 0.0), -1.2, 2.5, False, route_dir=10.0) == "exit"
    assert td.manual and td.blinker is None and td.active
    assert td.update(9.0, None, -1.2, 3.0, False, lane_ok=True) == "exit"
    assert td.update(9.5, None, -1.2, 3.0, False, lane_ok=False) == "exit"  # interrupted -> timer restarts
    assert td.update(10.0, None, -1.2, 3.0, False, lane_ok=True) == "exit"
    assert td.update(11.1, None, -1.2, 3.0, False, lane_ok=True) == "cooldown" and "lane found" in td.last_event
    # stopped at an intersection with no lanes visible -> crawl along the route (exit); give up if no lanes for too long
    te = TurnAssist()
    assert te.start_crawl(0.0, "no lane") and te.phase == "exit" and te.side is None
    assert not te.start_crawl(1.0, "again")
    assert te.update(21.0, None, 0.0, 2.0, False) == "exit"  # still route-following at 20 s (it used to stop at 20 s, stopping every 20 s)
    assert te.update(46.0, None, 0.0, 2.0, False) == "cooldown"
    # timeout protection: turning too long -> keep following the route waiting for lanes; too long again -> give up
    tc = to_manual("left", 1.0)
    assert tc.update(21.0, None, 0.0, 3.0, False, route_dir=-80.0) == "exit"
    assert tc.update(67.0, None, 0.0, 3.0, False) == "cooldown"
    # standing in the turn (held by the emergency brake) does not use up the 14 s (2026-12-19, D26: openpilot got the car 42 deg
    # into the turn before the bridge could reverse around what held it), but it does not go on for ever either
    tb = to_manual("right", -1.0)
    for k in range(1, 60):
        v = 3.0 if k <= 8 else 0.0
        assert tb.update(6.0 + k, None, -0.7, v, False, route_dir=20.0, lane_ok=True) == "manual", k
    assert 7.5 <= tb.moved_s <= 8.5
    assert tb.update(66.5, None, -0.7, 0.0, False, route_dir=20.0, lane_ok=True) == "cooldown" and "timeout" in tb.last_event
    tm = to_manual("right", -1.0)  # the same car moving all the time: 14 s as before
    assert [tm.update(6.0 + k, None, -0.7, 3.0, False, route_dir=20.0, lane_ok=True) for k in range(1, 16)][-2:] == ["manual", "cooldown"]


def test_pursuit_steers_toward_the_route_ahead():
    import numpy as np

    from opbridge.turnassist import pursuit

    straight = np.array([[x, 0.0] for x in np.arange(4, 30, 1.0)])
    k, brg, d = pursuit(straight, 8.0)
    assert abs(k) < 1e-6 and abs(brg) < 1e-6 and 7.9 < d < 9.1
    # right turn 10 m ahead (y goes negative): target point ahead-right -> negative curvature (right turn), positive bearing
    right = np.array([[x, 0.0] for x in np.arange(4, 11, 1.0)] + [[10.0, -y] for y in np.arange(1, 15, 1.0)])
    k, brg, d = pursuit(right, 12.0)
    assert k < -0.05 and brg > 30
    assert pursuit(None, 8.0) is None and pursuit(np.zeros((1, 2)), 8.0) is None


def test_engage_switch_double_press_and_driver_override():
    from opgta6 import protocol as P
    from opbridge.engage import EngageSwitch

    f = EngageSwitch()
    up, create = P.Pad(), P.Pad(buttons=P.BTN_SHARE)
    # a single press does not engage; two presses within 0.6 s do
    assert f.update(0.0, create) is None and f.update(0.1, up) is None and not f.armed
    assert f.update(1.0, create) is None and f.update(1.1, up) is None  # too far apart: counts as a new first press
    assert f.update(1.4, create) == "engage" and f.armed
    f.update(1.5, up)
    # holding Create while engaged is not a driver override; small stick movements (below the threshold) are not either
    assert f.update(2.0, create) is None and f.update(2.4, create) is None and f.armed
    f.update(2.5, up)
    assert f.update(3.0, P.Pad(lx=2000)) is None and f.update(3.5, P.Pad(lx=2000)) is None and f.armed
    # brake held for 0.25 s -> disengage
    assert f.update(4.0, P.Pad(l2=200)) is None
    assert f.update(4.3, P.Pad(l2=200)) == "disengage" and not f.armed and "brake" in f.last_event
    # press twice to engage again, twice to disengage
    for t, pad in ((5.0, create), (5.1, up), (5.2, create)):
        ev = f.update(t, pad)
    assert ev == "engage" and f.armed
    f.update(5.3, up)
    f.update(6.0, create)
    f.update(6.1, up)
    assert f.update(6.3, create) == "disengage" and not f.armed
    assert f.update(7.0, None) is None  # no telemetry: unchanged



def test_turn_assist_does_not_turn_twice_on_a_stale_instruction():
    from opbridge.navinstr import TurnInstr
    from opbridge.turnassist import TurnAssist

    ta = TurnAssist()
    ta.update(0.0, TurnInstr("right", 40.0), 0.0, 5.0, True)
    ta.update(0.5, TurnInstr("right", 28.0), 0.0, 4.0, True)
    ta.update(3.0, TurnInstr("right", 12.0), 0.0, 3.0, True, None, route_dir=80.0, corner_m=9.0)
    assert ta.phase == "manual"
    assert ta.update(5.0, TurnInstr("right", 0.0), -1.4, 3.0, False, None, route_dir=4.0, lane_ok=True) == "cooldown"
    # openpilot not yet re-engaged during cooldown (engaged=False) -> the cooldown must not be reset
    assert ta.update(5.2, TurnInstr("right", 0.0), -1.4, 3.0, False) == "cooldown"
    # cooldown over and GTA still shows "turn right, 0 m" (the turn just completed) -> do not turn again
    assert ta.update(11.0, TurnInstr("right", 0.0), -1.4, 5.0, True) == ""
    assert ta.update(12.0, TurnInstr("right", 0.0), -1.4, 5.0, True) == ""
    # switched to the next instruction (left turn 80 m) -> handled normally
    assert ta.update(14.0, TurnInstr("left", 60.0), -1.4, 8.0, True) == "approach"



def test_route_follower_keeps_the_lane_offset_and_slows_for_the_corner():
    import math

    import numpy as np

    from opbridge.turnassist import (FollowConfig, RouteFollower, curve_effect, heading_change_ahead, lane_line_offset,
                                     offset_path)

    def line(r_line: float) -> np.ndarray:
        """Navigation line in world coordinates: 2 m left of the car, 15 m ahead then a 90° right turn (line turn radius r_line), then 20 m straight."""
        xs = np.arange(0.0, 15.0, 1.0)
        a = np.radians(np.arange(0, 91, 5))
        arc = np.stack([15.0 + r_line * np.sin(a), 2.0 - r_line * (1 - np.cos(a))], axis=1)
        ex, ey = arc[-1]
        out = np.stack([np.full(20, ex), ey - np.arange(1.0, 21.0)], axis=1)
        return np.vstack([np.stack([xs, np.full_like(xs, 2.0)], axis=1), arc[1:], out])

    def ego(world: np.ndarray, x: float, y: float, h: float) -> np.ndarray:
        d = world - [x, y]
        c, s_ = math.cos(h), math.sin(h)
        q = np.stack([d[:, 0] * c + d[:, 1] * s_, -d[:, 0] * s_ + d[:, 1] * c], axis=1)
        k = int(np.argmin(np.hypot(q[:, 0], q[:, 1])))  # the minimap only draws the route ahead of the car: start from the nearest point, prepend the ego point
        return np.vstack([[[0.0, 0.0]], q[k:]])

    world = line(10.0)  # lane radius 8 m (measured full-lock curvature at low speed is about 0.14 -> a 7 m radius is the limit)
    route0 = ego(world, 0.0, 0.0, 0.0)
    off = lane_line_offset(route0)
    assert off is not None and abs(off - 2.0) < 0.05
    path = offset_path(route0, -off)  # stay 2 m right of the line (the original lane)
    near = path[(path[:, 0] > 3) & (path[:, 0] < 10)]
    assert np.all(np.abs(near[:, 1]) < 0.05)
    assert heading_change_ahead(path, 2.0, 12.0) < 5.0 and heading_change_ahead(path, 2.0, 40.0) > 80.0
    assert offset_path(route0, 8.0) is not None  # inward offset larger than the turn radius: points that fold back are removed

    # closed loop (kinematic car, stick -> curvature linear, first-order steering lag 0.2 s): turn through the intersection along a line parallel to the lane
    lane = offset_path(np.vstack([[[0.0, 0.0]], world]), -2.0)
    sl = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(lane, axis=0).T))])
    q = np.arange(0.0, sl[-1], 0.05)  # densify: measures distance to the path (segments), not to the vertices
    lane = np.stack([np.interp(q, sl, lane[:, 0]), np.interp(q, sl, lane[:, 1])], axis=1)
    # this tests corner geometry and slowing down; the plant has no pure delay -> turn off the Smith predictor (it compensates for the real car's 0.7 s delay and would overcompensate)
    f = RouteFollower(FollowConfig(smith=False, plant_gain=1.0))  # as the simulated car
    x = y = h = 0.0
    v, k_act, worst, t = 0.0, 0.0, 0.0, 0.0
    v_ts = []
    for i in range(int(25 / 0.05)):
        t = i * 0.05
        p = offset_path(ego(world, x, y, h), -2.0)
        st, thr, brk = f.step(t, p, v)
        if "v_t" in f.info:
            v_ts.append((x, f.info["v_t"]))
        k_cmd = -f.cfg.k_full * curve_effect(f.cfg.stick_curve, st)  # stick +right -> curvature (left positive): low-speed measured curve
        k_act += (k_cmd - k_act) * 0.05 / 0.2
        v = max(0.0, v + (3.0 * thr - 5.0 * brk - 0.3 * (v > 0)) * 0.05)
        x += v * math.cos(h) * 0.05
        y += v * math.sin(h) * 0.05
        h += v * k_act * 0.05
        if x > 2.0:  # offset_path trims the first 2.5 m of the reference path (it starts at x ≈ 1)
            worst = max(worst, float(np.min(np.hypot(lane[:, 0] - x, lane[:, 1] - y))))
        if y < -14.0:
            break
    assert y < -10.0, (x, y)  # turned and onto the new road
    assert abs(math.degrees(h) + 90.0) < 12.0, math.degrees(h)
    assert worst < 0.6, worst  # does not cut onto the sidewalk or into the oncoming lane
    assert min(vt for _, vt in v_ts) <= 9.0 and max(vt for xx, vt in v_ts if xx < 3.0) >= 12.0  # straight 13, corner 9 km/h
    # route lost: keep using the last one for 1 s, then center the steering and brake to a stop
    f2 = RouteFollower()
    for i in range(20):
        st, _, _ = f2.step(i * 0.05, offset_path(ego(world, 12.0, 0.0, 0.0), -2.0), 3.0)
    assert st > 0.05  # a right turn is just ahead
    assert f2.step(1.2, None, 3.0)[0] > 0.05
    for i in range(1, 60):
        st2, thr2, brk2 = f2.step(1.2 + i * 0.05, None, 3.0)
    assert abs(st2) < 0.1 and thr2 == 0.0 and brk2 > 0 and f2.info.get("lost")
    assert f2.step(5.0, None, 0.2)[2] == 0.0  # once stopped, release L2 (L2 at standstill = reverse)


def test_arrow_heading_rotates_route_into_the_car_frame():
    import numpy as np

    from opbridge.navinstr import rotate_route

    # car heading 30° right of the camera (the camera lags in turns): a point 10 m straight ahead of the camera is 30° left as seen from the car
    p = rotate_route(np.array([[10.0, 0.0]]), 30.0)[0]
    assert abs(np.degrees(np.arctan2(p[1], p[0])) - 30.0) < 1e-6 and abs(np.hypot(*p) - 10.0) < 1e-9



def test_aeb_does_not_treat_a_far_car_above_our_roof_as_hidden():
    from types import SimpleNamespace

    from opbridge.aeb import AebConfig, Cam, obstacles

    # 2026-11-20 real car: stopped at an intersection, an SUV parked at an angle about 10 m ahead had its box bottom only 0.3% below our roof -> treated as "hidden", width ratio gave 0.1 m,
    # and AEB kept braking. The box shape is normal (wheels visible) -> use the ground contact point (about 21 m away -> gap ~9 m)
    W, H = 1920, 1080
    cam = Cam(focal=1371.0, width=W, height=H, height_m=3.1, pitch_deg=6.5)
    ego = (0.372, 0.536, 0.582, 0.87)

    def det(box, name="car", conf=0.86):
        return SimpleNamespace(name=name, conf=conf, xyxy=(box[0] * W, box[1] * H, box[2] * W, box[3] * H))

    obs = obstacles([det(ego, conf=0.87), det((0.395, 0.406, 0.524, 0.539))], ego, cam, AebConfig())
    assert len(obs) == 1 and obs[0].how == "ground" and obs[0].gap_m > 6.0, obs
    # a near car that really is hidden: only its roof and rear window are visible (very flat box), box bottom on our roof line -> width ratio, very close
    obs = obstacles([det(ego, conf=0.87), det((0.38, 0.47, 0.58, 0.537))], ego, cam, AebConfig())
    assert len(obs) == 1 and obs[0].how == "width" and obs[0].gap_m < 3.0, obs
    # box bottom clearly below our roof (hidden) -> width ratio. A lead car of the same width just ahead of our front looks about 0.55-0.6 times as wide (0.12 / 0.21)
    obs = obstacles([det(ego, conf=0.87), det((0.42, 0.45, 0.54, 0.60))], ego, cam, AebConfig())
    assert len(obs) == 1 and obs[0].how == "width", obs
    # as wide as our car, fully inside the ego box horizontally, box bottom reaching into the ego box: the other half of our own vehicle (a semi split into two boxes), not a lead car
    obs = obstacles([det(ego, conf=0.87), det((0.40, 0.45, 0.56, 0.60))], ego, cam, AebConfig())
    assert obs == [], obs



def test_arrow_heading_handles_the_light_minimap_theme():
    """The daytime minimap uses a light theme: the arrow becomes a dark "➤" in a white circle (at night it is white in a dark circle). Both must give the heading."""
    import math

    import cv2
    import numpy as np

    from opbridge.navinstr import ARROW_C, arrow_heading

    def frame(deg: float, light: bool) -> np.ndarray:
        img = np.full((1080, 1920, 3), 200 if light else 120, np.uint8)
        cx, cy = ARROW_C
        cv2.circle(img, (int(round(cx * 8)), int(round(cy * 8))), 8 * 8, (60, 60, 60), 2 * 8, shift=3)
        cv2.circle(img, (int(round(cx * 8)), int(round(cy * 8))), 7 * 8, (245, 245, 245) if light else (70, 70, 70), -1, shift=3)
        a = math.radians(deg)
        fwd, left = np.array([math.sin(a), -math.cos(a)]), np.array([-math.cos(a), -math.sin(a)])
        c = np.array([cx, cy])
        tip, back_l, back_r, notch = c + 4.5 * fwd, c - 3.5 * fwd + 3.5 * left, c - 3.5 * fwd - 3.5 * left, c - 1.5 * fwd
        poly = np.round(np.array([tip, back_l, notch, back_r]) * 8).astype(np.int32)
        cv2.fillPoly(img, [poly], (50, 50, 50) if light else (250, 250, 250), shift=3)
        return img

    for light in (False, True):
        for deg in (0.0, 30.0, -60.0, 120.0):
            got = arrow_heading(frame(deg, light))
            assert got is not None and abs((got - deg + 180) % 360 - 180) < 6.0, (light, deg, got)


def test_on_foot_detects_the_player_outside_the_car():
    from types import SimpleNamespace

    from opbridge.egocar import on_foot

    W, H = 1920, 1080

    def det(name, box, conf=0.8):
        return SimpleNamespace(name=name, conf=conf, xyxy=(box[0] * W, box[1] * H, box[2] * W, box[3] * H))

    person = det("person", (0.44, 0.40, 0.56, 0.95))
    car = det("car", (0.38, 0.52, 0.62, 0.86))
    assert on_foot([person], W, H)
    assert not on_foot([car], W, H)  # in a car: our own car is in the center
    driver = det("person", (0.45, 0.50, 0.55, 0.78))  # driver seen through the rear window: inside our car box, feet above the car bottom
    assert not on_foot([driver, car], W, H)  # a driver visible in the rear window still counts as in the car
    assert not on_foot([det("person", (0.05, 0.40, 0.15, 0.95))], W, H)  # pedestrian at the roadside
    # run 77: respawned in front of a big truck; the player stands in front of it (feet at 0.98, truck bottom at 0.75) and off to the right (cx 0.71) -> on foot
    truck = det("truck", (0.26, 0.15, 0.60, 0.75))
    assert on_foot([det("person", (0.64, 0.30, 0.78, 0.98)), truck], W, H)
    assert on_foot([person, car], W, H)  # the person's feet (0.95) are closer than the car bottom (0.86): standing in front of the car
    # 2026-11-22 sea bridge: riding a motorcycle (bike box only 6% wide, directly below the person) -> not on foot; a motorcycle parked nearby does not count
    rider = det("person", (0.455, 0.495, 0.545, 0.84))
    bike = det("motorcycle", (0.47, 0.69, 0.53, 0.92), conf=0.5)
    assert not on_foot([rider, bike], W, H)
    assert on_foot([rider, det("motorcycle", (0.70, 0.69, 0.76, 0.92))], W, H)
    from opbridge.egocar import riding

    assert riding([rider, bike], W, H) and not riding([rider], W, H) and not riding([car], W, H)


def test_on_foot_on_saved_motorcycle_frame():

    from opgta6.vision.detector import ObjectDetector
    from opbridge.egocar import on_foot

    from conftest import game_frame, require_file

    root = Path(__file__).resolve().parents[1]
    im = game_frame("riding_motorcycle.jpg")
    det = ObjectDetector(str(require_file(root / "models/yolo/yolo26n_384x640.mlpackage", "YOLO model (scripts/setup_mac.sh)")))
    assert not on_foot(det.detect(im), im.shape[1], im.shape[0])


def test_send_pacer_never_sends_two_frames_back_to_back():
    """modeld takes ~34 ms per frame: two frames sent back to back skip a frame id -> cameraOdometry invalid -> commIssue. Must not burst to catch up after a slow frame either."""
    from opbridge.frames import SendPacer

    p = SendPacer(0.048)
    t, gaps = 0.0, []
    # per-frame processing time varies (including one 120 ms stall)
    for proc in [0.016, 0.016, 0.120, 0.010, 0.010, 0.030, 0.016]:
        t += proc
        t += p.wait_s(t)
        gaps.append(p.sent(t))
    assert gaps[0] == 0.0
    assert all(g >= 0.048 - 1e-9 for g in gaps[1:]), gaps
    assert abs(gaps[3] - 0.048) < 1e-9  # no catching up after the stall: the next frame is still 48 ms later


def test_lead_veto_drops_only_unconfirmed_seam_leads(tmp_path):
    """The virtual camera's fill-area seam is seen as "a car ~11 m ahead at our speed": veto it when YOLO does not see one; do not veto when YOLO sees it or it is a real stopped car."""
    import time

    from opbridge.leadveto import LeadVeto, write_veto

    lv = LeadVeto()
    seam = (11.5, 0.4, 5.0, 0.8)  # x, y, v, prob
    # YOLO fresh, nothing on the path: veto only after 0.4 s
    assert lv.update(0.0, seam, 5.0, 0.0, None) == 0.0
    assert lv.update(0.3, seam, 5.0, 0.3, None) == 0.0
    mx = lv.update(0.5, seam, 5.0, 0.5, None)
    assert abs(mx - 14.5) < 1e-9 and lv.count == 1
    # YOLO sees a car at 8 m -> the lead is real, lift the veto immediately
    assert lv.update(0.6, seam, 5.0, 0.6, 8.0) == 0.0
    # a real stopped car (we do 5 m/s, lead 0) -> not the seam
    for t in (1.0, 1.5, 2.0):
        assert lv.update(t, (11.0, 0.0, 0.0, 0.9), 5.0, t, None) == 0.0
    # distant lead (30 m), low-probability lead, stale YOLO result -> no veto
    for t in (3.0, 3.5, 4.0):
        assert lv.update(t, (30.0, 0.0, 5.0, 0.9), 5.0, t, None) == 0.0
    for t in (5.0, 5.5, 6.0):
        assert lv.update(t, (11.0, 0.0, 5.0, 0.2), 5.0, t, None) == 0.0
    for t in (7.0, 7.5, 8.0):
        assert lv.update(t, seam, 5.0, t - 1.0, None) == 0.0
    # file format: openpilot's opgta6_veto.py reads "<monotonic> <max_x>"
    p = str(tmp_path / "veto")
    write_veto(14.5, p)
    t, x = open(p).read().split()
    assert abs(float(x) - 14.5) < 1e-9 and abs(time.monotonic() - float(t)) < 1.0


def test_autopitch_corrects_within_bounds_and_resets():
    """Road slope -> pitch correction: a stationary 2 s window corrects by -slope (at most 1° per step); at most 3° from the starting pitch; reset clears the state.
    2026-11-20: it also corrected while walking or riding a bus, drifting from 6.5° all the way to 14° and sticking there (a sedan is actually about 5.5°)."""
    from opbridge.autopitch import AutoPitch

    ap = AutoPitch(6.5)
    assert (ap.lo, ap.hi) == (3.5, 9.5)

    def window(t0, slope, pitch, still=True, n=25, dt=0.1):
        ap.drop()  # each segment starts a fresh window (run.py also skips 1 s of samples after swapping the table)
        out = None
        for i in range(n):
            r = ap.add(t0 + i * dt, slope, still, pitch)
            out = r if r is not None else out
        return out

    # assumed pitch too large (slope +1.4°) -> correct down by at most 1° per standing step
    # (standing slopes below 1° are left alone before the first drive since 2026-12-23: autopitch still_ok_deg)
    assert abs(window(0.0, 1.4, 6.5) - 5.5) < 1e-9 and ap.state == "correcting" and not ap.at_limit
    assert window(5.0, 0.8, 5.5) is None and ap.state == "converged"
    # keeps asking for more (negative slope) -> at most 1° per step; standing (before the first drive) stops 1° from the start
    # (2026-12-23, D176) and counts as settled; while moving it goes on to the 9.5 limit and sets at_limit
    p = 6.5
    for k in range(6):
        r = window(10.0 + 3 * k, -4.0, p)
        p = r if r is not None else p
    assert abs(p - 7.5) < 1e-9 and ap.at_limit and ap.state == "converged"
    for k in range(12):
        r = window(30.0 + 5 * k, -4.0, p, still=False, n=45)
        p = r if r is not None else p
    assert abs(p - 9.5) < 1e-9 and ap.at_limit
    assert window(95.0, -4.0, 9.5, still=False, n=45) is None  # already at the limit: no more table swaps (the old version rebuilt 14 -> 14 every 2 s)
    # converged
    assert window(150.0, 0.05, 6.0) is None and ap.state == "converged"
    # drop(): a half-filled window is discarded -> a full 2 s must be collected again
    for i in range(15):
        ap.add(160.0 + i * 0.1, 0.8, True, 6.0)
    ap.drop()
    assert ap.add(161.6, 0.8, True, 6.0) is None and len(ap.slopes) == 1
    # reset(): back to unknown, first-sample time cleared (the 30 s calibration gate on engaging starts over)
    ap.reset()
    assert ap.state == "unknown" and ap.first_t is None and not ap.slopes and not ap.gave_up
    # while driving: 4 s window, gain 0.6, at most 0.3° per step
    assert abs(window(170.0, 1.0, 6.5, still=False, n=45) - 6.2) < 1e-9


def test_engage_gas_override_keeps_engaged_only_when_bridge_merges():
    """openpilot / Tesla: pressing the throttle does not disengage. When the bridge merges the throttle (telemetry TEL_GAS_OVERRIDE), R2 is not an override; without merging it still disengages."""
    from opgta6 import protocol as P
    from opbridge.engage import EngageSwitch

    def press(sw, t):
        sw.update(t, P.Pad(buttons=P.BTN_SHARE))
        sw.update(t + 0.05, P.Pad())

    gas = P.Pad(r2=200)
    sw = EngageSwitch()
    press(sw, 0.0)
    press(sw, 0.2)
    assert sw.armed
    for i in range(10):  # 1 s of throttle, merged by the bridge
        assert sw.update(1.0 + 0.1 * i, gas, gas_merged=True) is None
    assert sw.armed
    # throttle + brake -> disengage
    for i in range(4):
        ev = sw.update(3.0 + 0.1 * i, P.Pad(l2=200, r2=200), gas_merged=True)
    assert not sw.armed and ev == "disengage" and "brake" in sw.last_event
    # old bridge (no merging): throttle = disengage
    sw2 = EngageSwitch()
    press(sw2, 0.0)
    press(sw2, 0.2)
    for i in range(4):
        sw2.update(1.0 + 0.1 * i, gas)
    assert not sw2.armed and "throttle" in sw2.last_event


def test_aeb_vehicle_beside_the_roof_corner_is_not_hidden():
    """2026-11-20 real car: a pickup in the next lane ahead-right, box center right on the edge of our car box, box bottom 3% below our roof -> the old rule treated it as "hidden",
    width ratio gave 0 m -> hard braking at 26 km/h. Less than half overlap -> use the ground contact point (in the next lane -> not in the path)."""
    from types import SimpleNamespace

    from opbridge.aeb import AebConfig, Cam, obstacles

    W, H = 1920, 1080
    cam = Cam(focal=1371.0, width=W, height=H, height_m=3.1, pitch_deg=6.5)
    ego = (0.412, 0.529, 0.596, 0.809)

    def det(box, name="truck", conf=0.6):
        return SimpleNamespace(name=name, conf=conf, xyxy=(box[0] * W, box[1] * H, box[2] * W, box[3] * H))

    obs = obstacles([det((0.535, 0.383, 0.666, 0.559))], ego, cam, AebConfig())
    assert all(o.how != "width" for o in obs) and all(o.gap_m > 3.0 for o in obs), obs
    # a hidden truck straight ahead that is wider than our car (overlap = our full width) -> still counts as hidden and very close
    obs = obstacles([det((0.36, 0.30, 0.65, 0.56))], ego, cam, AebConfig())
    assert len(obs) == 1 and obs[0].how == "width" and obs[0].gap_m < 3.0, obs


def test_speed_scale_ignores_windows_near_the_destination():
    """Near the destination the navigation distance shrinks more slowly than the actual travel: do not learn (2026-11-20 measured 0.64 -> the scale dropped to 0.85 and was even saved)."""
    from opbridge.routeodo import SpeedScaleCalibrator

    cal = SpeedScaleCalibrator(1.0)
    t, d = 0.0, 260.0
    out = []
    for _ in range(140):  # 14 s at 10 Hz; estimate 10 m/s, navigation distance shrinks only 6.4 m/s
        t += 0.1
        cal.add_est(t, 10.0)
        d -= 0.64
        if int(round(t * 10)) % 10 == 0:
            r = cal.add_gt(t, d)
            out.append(r)
    assert all(r is None for r in out) and cal.scale == 1.0, (out, cal.last_info)
    assert "destination" in cal.last_info or "ratio" in cal.last_info


def test_stop_latch_holds_red_light_stop_until_model_wants_to_go():
    """openpilot patch 0008 (opgta6_stop.py): after the model brakes the car to a stop (red light), acceleration at standstill is only -0.2 -> the old mode 3 handed over to cruise +2 ->
    the car crept into the intersection bit by bit (measured 2026-11-20). Latch: no acceleration while the model still says should_stop; release when the model wants to go (1 s), the lead drives off, or the 45 s limit is hit."""
    import importlib.util

    import pytest

    from opbridge.opdir import openpilot_dir

    p = openpilot_dir() / "openpilot/selfdrive/controls/lib/opgta6_stop.py"
    if not p.exists():
        pytest.skip("patched openpilot checkout not found (scripts/setup_openpilot.sh)")
    spec = importlib.util.spec_from_file_location("opgta6_stop", p)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    sl = m.StopLatch()
    t = 0.0
    # slowing for a red light (e2e -1.2, the plan source): no intervention above 18 km/h; below that = approach hold (e2e in control)
    for v in (10.0, 8.0, 6.0, 4.0, 2.0, 1.2):
        assert sl.update(t, v, -1.2, False, True, True) == (v < m.APPROACH_V)
        t += 0.5
    # stopped: e2e -0.22, should_stop -> latched
    assert sl.update(t, 0.0, -0.22, True, True, True)
    # waiting at the red light: should_stop occasionally flickers to False (under 1 s) -> still latched
    for i in range(200):
        t += 0.05
        assert sl.update(t, 0.0, -0.1, i % 7 != 0, False, True)
    # green light: the model says no need to stop for 1 s straight -> release
    for _ in range(19):
        t += 0.05
        assert sl.update(t, 0.0, 0.05, False, False, True)
    t += 0.11  # 1.01 s since the first "wants to go" sample
    assert not sl.update(t, 0.0, 0.05, False, False, True)
    # stopping after only mild deceleration (never reaching -0.6) -> no latch (avoids 45 s phantom stops on unmarked roads)
    sl2 = m.StopLatch()
    t = 100.0
    for v in (3.0, 2.0, 1.0, 0.5):
        sl2.update(t, v, -0.3, False, True, True)
        t += 0.5
    assert not sl2.update(t, 0.0, -0.25, True, True, True)
    # lead drives off -> release; 45 s limit -> release; not engaged -> no latch
    sl3 = m.StopLatch()
    sl3.update(200.0, 2.0, -1.0, False, True, True)
    assert sl3.update(200.5, 0.0, -0.2, True, True, True)
    assert not sl3.update(201.0, 0.0, -0.2, True, False, True, lead_driving_off=True)
    sl4 = m.StopLatch()
    sl4.update(300.0, 2.0, -1.0, False, True, True)
    assert sl4.update(300.5, 0.0, -0.2, True, True, True)
    assert sl4.update(340.0, 0.0, -0.2, True, False, True)
    assert not sl4.update(346.0, 0.0, -0.2, True, False, True)
    assert not m.StopLatch().update(0.0, 0.0, -1.0, True, True, False)
    # T-junction (2026-11-20): after braking to 8 km/h the model only asks for -0.13 and the car is still rolling -> e2e stays in control (the old rule handed over to cruise +2 -> shot through the intersection)
    sl5 = m.StopLatch()
    sl5.update(500.0, 6.0, -1.1, False, True, True)
    assert sl5.update(501.0, 2.3, -0.13, False, False, True)
    assert sl5.update(503.0, 2.0, -0.10, False, False, True)
    assert not sl5.update(503.5, 2.0, 0.4, False, False, True)  # model wants to accelerate -> let go
    assert not sl5.update(506.0, 2.0, -0.10, False, False, True)  # no deliberate braking for 4 s -> let go
    assert not sl5.update(506.5, 9.0, -0.5, False, False, True)  # fast (32 km/h): original mode 3 rules apply


def test_aeb_high_speed_brake_needs_openpilot_lead_confirmation():
    """At high speed (> 8 m/s) an AEB hard brake needs confirmation from openpilot's lead; without it, only cut the throttle. At close range (< 6 m) or low speed, brake directly as before."""
    from opbridge.aeb import Aeb, Obstacle

    o = Obstacle("car", 0.8, 14.0, 1.3, "ground", (0.6, 0.4, 0.7, 0.5))
    a = Aeb()
    a.observe(0.0, [o])
    assert a.update(0.0, 20.0, None) == "cut"  # 72 km/h, 14 m, openpilot sees no lead -> cut throttle only
    a = Aeb()
    a.observe(0.0, [o])
    assert a.update(0.0, 20.0, 15.5) == "brake"  # openpilot also sees a lead at 15.5 m -> brake
    a = Aeb()
    a.observe(0.0, [o])
    assert a.update(0.0, 20.0, 40.0) == "cut"  # openpilot's lead is at 40 m (a different car) -> not a confirmation
    near = Obstacle("car", 0.8, 4.0, 0.2, "width", (0.45, 0.4, 0.55, 0.56))
    a = Aeb()
    a.observe(0.0, [near])
    assert a.update(0.0, 20.0, None) == "brake"  # 4 m: always trust our own detection
    a = Aeb()
    a.observe(0.0, [Obstacle("car", 0.8, 5.0, 0.2, "ground", (0.45, 0.4, 0.55, 0.5))])
    assert a.update(0.0, 5.0, None) == "brake"  # low speed (18 km/h): as before


def test_virtual_camera_yaw_points_the_view_along_the_car_heading():
    """In a bend the chase camera lags the car heading by δ (minimap arrow, right positive): after pack(yaw_deg=δ), a ground point 30 m along the heading appears at the
    center of the output frame (without compensation it is f·tanδ to the right). Distance rows are unchanged (pure rotation)."""
    import math

    from opbridge.frames import ChaseCam, VCamSpec, VirtualCamera

    vc = VirtualCamera(ChaseCam(), VCamSpec(x_m=1.0, height_m=2.2, pitch_deg=0.0), temporal=False)
    for d in (6.0, -8.0):
        a = math.radians(d)
        gx, gy = 30.0 * math.cos(a), -30.0 * math.sin(a)  # heading δ to the right: points ahead are to the right in camera coordinates (y left positive -> negative)
        us, vs = vc.ground_to_src(gx, gy)
        nv12 = np.zeros((1620, 1920), np.uint8)
        nv12[1080:] = 128
        nv12[int(vs) - 3: int(vs) + 4, int(us) - 3: int(us) + 4] = 255

        def centroid(yaw):
            buf = np.frombuffer(vc.pack(nv12, yaw_deg=yaw), np.uint8)
            y = buf[: vc.stride * vc.y_height].reshape(vc.y_height, vc.stride)[:1208, :1928]
            ys, xs = np.nonzero(y > 128)
            return xs.mean(), ys.mean()

        u0, _ = centroid(0.0)
        u1, v1 = centroid(d)
        assert abs(u0 - (964 + vc.f * math.tan(a))) < 6, (d, u0)  # no compensation: off by f·tanδ
        assert abs(u1 - 964) < 4, (d, u1)  # compensated: dead center
        assert abs(v1 - vc.ground_to_dst(30.0, 0.0)[1]) < 6
    # below 0.2° it is skipped (saves 4 ms): result identical to 0
    nv12 = np.random.default_rng(0).integers(0, 255, (1620, 1920), dtype=np.uint8)
    assert vc.pack(nv12, yaw_deg=0.1) == vc.pack(nv12, yaw_deg=0.0)


def test_arrow_heading_luma_matches_bgr():
    """The NV12 luma-plane arrow reading matches the BGR version (virtual camera yaw compensation reads it every second frame without converting the whole frame to BGR). Tests both night and day themes."""
    import math

    import cv2

    from opbridge.navinstr import ARROW_C, arrow_heading, arrow_heading_luma

    def frame(deg: float, light: bool) -> np.ndarray:
        img = np.full((1080, 1920, 3), 200 if light else 120, np.uint8)
        cx, cy = ARROW_C
        cv2.circle(img, (int(round(cx * 8)), int(round(cy * 8))), 8 * 8, (60, 60, 60), 2 * 8, shift=3)
        cv2.circle(img, (int(round(cx * 8)), int(round(cy * 8))), 7 * 8, (245, 245, 245) if light else (70, 70, 70), -1, shift=3)
        a = math.radians(deg)
        fwd, left = np.array([math.sin(a), -math.cos(a)]), np.array([-math.cos(a), -math.sin(a)])
        c = np.array([cx, cy])
        tip, back_l, back_r, notch = c + 4.5 * fwd, c - 3.5 * fwd + 3.5 * left, c - 3.5 * fwd - 3.5 * left, c - 1.5 * fwd
        poly = np.round(np.array([tip, back_l, notch, back_r]) * 8).astype(np.int32)
        cv2.fillPoly(img, [poly], (50, 50, 50) if light else (250, 250, 250), shift=3)
        return img

    for light in (False, True):
        for deg in (0.0, 7.0, -12.0, 30.0):
            bgr = frame(deg, light)
            y = cv2.cvtColor(bgr, cv2.COLOR_BGR2YUV_I420)[:1080]
            y = (16 + y.astype(np.float32) * 219.0 / 255.0).round().astype(np.uint8)  # video range, like rpbridge's NV12
            a, b = arrow_heading(bgr), arrow_heading_luma(y)
            assert a is not None and b is not None and abs((a - b + 180) % 360 - 180) < 2.0, (light, deg, a, b)


def test_virtual_camera_billboard_stands_vehicles_upright():
    """Ground projection flattens a lead car (a 1.5 m tall car 30 m away is only 60% as tall in the virtual camera, with its roof below the horizon); the billboard stands it back up:
    roof and bottom appear on the rows the virtual camera projects them to."""
    from opbridge.frames import ChaseCam, VCamSpec, VirtualCamera

    vc = VirtualCamera(ChaseCam(), VCamSpec(x_m=1.0, height_m=1.5, pitch_deg=0.0), temporal=False)
    d, half_w, top = 30.0, 0.9, 1.5
    us, vs, _ = vc._project_src(vc.src, np.array([d, d, d, d]), np.array([half_w, -half_w, half_w, -half_w]),
                                np.array([0.0, 0.0, top, top]))
    u0, u1, v0, v1 = float(us.min()), float(us.max()), float(vs.min()), float(vs.max())
    nv12 = np.full((1620, 1920), 60, np.uint8)
    nv12[1080:] = 128
    nv12[int(v0):int(v1), int(u0):int(u1)] = 230
    ego = (0.40, 0.62, 0.60, 0.95)
    boxes = vc.billboard_boxes([("car", 0.9, (u0, v0, u1, v1))], ego, 1920, 1080)
    assert len(boxes) == 1 and abs(boxes[0][4] - d) < 1.0, boxes

    def bright_rows(bb):
        buf = np.frombuffer(vc.pack(nv12, billboards=bb), np.uint8)
        y = buf[: vc.stride * vc.y_height].reshape(vc.y_height, vc.stride)[:1208, :1928]
        rows = np.nonzero((y[:, 900:1028] > 150).any(axis=1))[0]
        return rows.min(), rows.max()

    top_bb, bot_bb = bright_rows(boxes)
    top_ipm, _ = bright_rows(None)
    want_top = vc._dst_of(d, 0.0, top)[1]
    want_bot = vc._dst_of(d, 0.0, 0.0)[1]
    assert abs(top_bb - want_top) < 4 and abs(bot_bb - want_bot) < 4, (top_bb, bot_bb, want_top, want_bot)
    assert top_ipm > top_bb + 8, (top_ipm, top_bb)  # without billboard: the roof is pushed much lower


def test_speed_tracker_releases_throttle_when_the_plan_decelerates():
    """2026-11-20 intersection: the model asked for -1.9 m/s², but the tracker (integral ≈ throttle holding 50 km/h) switched between throttle 0.43 and braking and only slowed 1.4.
    Clear planned deceleration -> throttle 0; the part beyond GTA engine braking (about 1.2 m/s²) uses L2; no L2 while stopped (it would reverse)."""
    from opbridge.actuators import SpeedTracker

    st = SpeedTracker()
    st.i = 0.5  # already learned the throttle that holds cruise speed
    st.v_ref = 13.0
    thr, brk = st.step(13.0, -1.9, 13.2, 0.01)  # reference speed only 0.2 below actual (old version: kept the throttle on)
    assert thr == 0.0 and 0.05 < brk < 0.2, (thr, brk)
    thr, brk = st.step(13.0, -0.8, 13.0, 0.01)  # gentle deceleration: just release the throttle (engine braking is enough)
    assert thr == 0.0 and brk == 0.0, (thr, brk)
    assert st.i == 0.5  # the integral was not wound down
    thr, brk = st.step(13.0, -0.2, 13.0, 0.01)  # nearly constant speed: hold with the integral as usual
    assert thr > 0.3 and brk == 0.0
    st.v_ref = 0.0
    assert st.step(0.0, -1.5, 0.2, 0.01) == (0.0, 0.0)  # stopped: no L2


def test_route_follower_delay_compensation_stops_the_weave():
    """Real car: stick -> turning takes about 0.6-0.9 s (2026-11-20 log). Pure pursuit only looks 4-5 m ahead: a closed-loop simulation with 0.8 s delay drifts up to 2 m and swings lock to lock.
    Delay compensation (computed from the predicted position 0.7 s ahead) -> stays within 0.5 m and no longer weaves on the straight after the bend."""
    import math
    from collections import deque

    import numpy as np

    from opbridge.turnassist import FollowConfig, RouteFollower, curve_effect, offset_path, predict_path

    # predict_path: driving straight -> the route shifts backwards; turning left -> it rotates to the right
    p = np.array([[0.0, 0.0], [5.0, 0.0], [10.0, 0.0]])
    q = predict_path(p, 2.0, 0.0, 1.0)
    assert np.allclose(q[1:], [[3.0, 0.0], [8.0, 0.0]])
    q = predict_path(np.array([[0.0, 0.0], [10.0, 0.0], [20.0, 0.0]]), 5.0, 0.2, 1.0)
    assert q[-1][1] < -1.0  # heading has already turned left -> a point that was straight ahead is now on the right

    def line():
        xs = np.arange(0.0, 15.0, 1.0)
        a = np.radians(np.arange(0, 91, 5))
        arc = np.stack([15.0 + 10.0 * np.sin(a), 2.0 - 10.0 * (1 - np.cos(a))], axis=1)  # lane radius 8 m
        out = np.stack([np.full(60, arc[-1][0]), arc[-1][1] - np.arange(1.0, 61.0)], axis=1)
        return np.vstack([np.stack([xs, np.full_like(xs, 2.0)], axis=1), arc[1:], out])

    def ego(world, x, y, h):
        d = world - [x, y]
        c, s_ = math.cos(h), math.sin(h)
        q = np.stack([d[:, 0] * c + d[:, 1] * s_, -d[:, 0] * s_ + d[:, 1] * c], axis=1)
        return np.vstack([[[0.0, 0.0]], q[int(np.argmin(np.hypot(q[:, 0], q[:, 1]))):]])

    def run(use_yaw: bool, smith: bool = False) -> float:
        world = line()
        lane = offset_path(np.vstack([[[0.0, 0.0]], world]), -2.0)
        sl = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(lane, axis=0).T))])
        qq = np.arange(0.0, sl[-1], 0.05)
        lane = np.stack([np.interp(qq, sl, lane[:, 0]), np.interp(qq, sl, lane[:, 1])], axis=1)
        f = RouteFollower(FollowConfig(smith=smith, predict_s=0.7, plant_gain=1.0))  # the simulated car: gain 1, 0.8 s
        x = y = h = v = k_act = worst = 0.0
        cmd = deque([0.0] * 16)  # 0.8 s pure delay
        for i in range(800):
            t = i * 0.05
            path = offset_path(ego(world, x, y, h), -2.0)
            st, thr, brk = f.step(t, path, v, yaw_rate=v * k_act if use_yaw else None)
            cmd.append(-f.cfg.k_full * curve_effect(f.cfg.stick_curve, st))  # plant = low-speed measured curve
            k_act += (cmd.popleft() - k_act) * 0.05 / 0.2
            v = max(0.0, v + (3.0 * thr - 5.0 * brk - 0.3 * (v > 0)) * 0.05)
            x += v * math.cos(h) * 0.05
            y += v * math.sin(h) * 0.05
            h += v * k_act * 0.05
            if x > 2.0:
                worst = max(worst, float(np.min(np.hypot(lane[:, 0] - x, lane[:, 1] - y))))
            if y < -40.0:
                break
        return worst

    without, with_comp, with_smith = run(False), run(True), run(False, smith=True)
    print("worst without / yaw extrapolation / Smith:", without, with_comp, with_smith)
    assert without > 1.0, without  # reproduces the real car's weaving
    assert with_comp < 0.6 * without, (without, with_comp)
    assert with_smith < 0.6 * without, (without, with_smith)  # predicts from the commands sent: no yaw-rate measurement needed


def test_wrong_way_yellow_line_side_and_recovery():
    """Wrong-way detection: yellow line on the car's right = oncoming lane (2026-11-20: after a ramp exit and lane merge the car drove the wrong way all along and got pulled out by an NPC).
    Synthetic chase camera frame (grey road + yellow line on the ground) -> lateral position in body coordinates; the state machine needs 1.2 s to trigger and 2 s of yellow line on the left to clear."""
    import math

    import cv2
    import numpy as np

    from opbridge.turnassist import KeepAssist
    from opbridge.wrongway import WrongWay, YellowLine, left_line_is_yellow, recovery_path, yellow_lines

    hfov, cam_h, cam_x, pitch = 70.0, 3.1, -9.6, 7.0
    W, H = 1920, 1080
    f = 0.5 * W / math.tan(math.radians(hfov) / 2)
    p = math.radians(pitch)
    R = np.array([[0.0, -1.0, 0.0], [-math.sin(p), 0.0, -math.cos(p)], [math.cos(p), 0.0, -math.sin(p)]])

    def project(xc, y):  # ground point in body coordinates -> source pixel
        q = R @ np.array([xc - cam_x, y, -cam_h])
        return f * q[0] / q[2] + W / 2, f * q[1] / q[2] + H / 2

    def frame(y_line):
        img = np.full((H, W, 3), 95, np.uint8)
        img[: H // 3] = (200, 160, 120)  # sky
        for x0 in np.arange(1.0, 40.0, 0.5):  # 15 cm wide yellow marking, drawn as a series of quads
            quad = [project(x0, y_line + 0.075), project(x0 + 0.5, y_line + 0.075),
                    project(x0 + 0.5, y_line - 0.075), project(x0, y_line - 0.075)]
            cv2.fillConvexPoly(img, np.round(np.array(quad)).astype(np.int32), (40, 185, 225))
        return img

    for y_true in (-2.0, 2.0, -3.8):
        lines = yellow_lines(frame(y_true), hfov, cam_h, cam_x, pitch, None, 0.0)
        assert lines, y_true
        best = min(lines, key=lambda q: abs(q.y_m - y_true))
        assert abs(best.y_m - y_true) < 0.4 and abs(best.angle_deg) < 3.0, (y_true, lines)
    # heading 10° right of the camera (arrow angle +10): yellow line at -2 m in camera coordinates, parallel to the camera -> slanted left in body coordinates
    lines = yellow_lines(frame(-2.0), hfov, cam_h, cam_x, pitch, None, 10.0)
    assert lines and all(q.angle_deg > 5.0 for q in lines), lines

    ww = WrongWay()
    right = [YellowLine(-3.5, 0.0, 300)]
    left = [YellowLine(+2.0, 0.0, 300)]
    assert not ww.update(0.0, right) and not ww.update(1.0, right)
    assert ww.update(1.3, right) and ww.last == "right"
    assert ww.update(1.5, []) and ww.update(2.0, left)  # mid lane crossing: not cleared yet
    assert ww.update(3.6, left)  # yellow line on the left for only 1.6 s
    assert not ww.update(4.1, left)  # 2 s -> back on the right side
    w2 = WrongWay()
    w2.update(0.0, right); w2.update(1.3, right)
    assert w2.update(5.0, []) and w2.update(9.0, [])  # losing sight of the yellow line (bend, backlight) must not immediately count as back on the right
    assert w2.update(12.9, []) and not w2.update(13.1, [])  # nothing seen for 8 s since 5.0 -> cleared
    assert not ww.update(4.0, [YellowLine(-3.0, 0.0, 300), YellowLine(+2.0, 0.0, 300)])  # yellow on both sides (center two-way left-turn lane)

    path = recovery_path(right)
    assert abs(float(np.interp(6.0, path[:, 0], path[:, 1])) - (-3.5 - 1.9)) < 1e-6
    assert left_line_is_yellow(left) and not left_line_is_yellow(right) and not left_line_is_yellow([YellowLine(7.0, 0, 1)])

    class Instr:
        kind, side, dist_m = "keep", "left", 150.0

    ka = KeepAssist()
    assert ka.update(0.0, Instr(), 15.0, True, None, 0, left_yellow=True) == "hold"
    assert ka.blinker is None and "yellow" in ka.last_event
    ka2 = KeepAssist()
    assert ka2.update(0.0, Instr(), 15.0, True, None, 0, left_yellow=False) == "signal"


def test_turn_waits_while_openpilot_is_stopping_at_the_junction():
    """openpilot is stopping before a GPS turn (red light / stop line / lead car) -> do not take over yet (route following ignores traffic lights; 2026-11-20 early-morning left turn at a red light).
    Route following through the turn starts only when it wants to go (hold=False); after waiting too long (hold_max_s) it starts anyway, so it never gets stuck at an unsignalled junction."""
    from opbridge.navinstr import TurnInstr
    from opbridge.turnassist import TurnAssist

    def approach(side: str) -> TurnAssist:
        ta = TurnAssist()
        ta.update(0.0, TurnInstr(side, 40.0), 0.0, 5.0, True)
        ta.update(0.5, TurnInstr(side, 29.0), 0.0, 4.0, True)
        # approaching while braking (openpilot wants to stop: hold): GPS 11 m, corner on the minimap -> would normally start the turn, but wait first
        assert ta.update(6.0, TurnInstr(side, 11.0), 0.0, 3.5, True, corner_m=11.0, hold=True) == "approach"
        assert "waiting" in ta.last_event
        return ta

    ta = approach("left")
    assert ta.update(20.0, TurnInstr("left", 10.0), 0.0, 0.0, True, corner_m=10.0, hold=True) == "approach"  # red light
    assert ta.update(21.0, TurnInstr("left", 10.0), 0.0, 0.5, True, corner_m=10.0, hold=False) == "manual"  # green light
    tb = approach("right")
    assert tb.update(36.5, TurnInstr("right", 10.0), 0.0, 0.0, True, corner_m=10.0, hold=True) == "manual"  # waited 30 s


def test_aeb_corridor_follows_the_car_heading_and_path_curvature():
    """The AEB corridor follows the car heading (minimap arrow angle) and bends with the path curvature (2026-11-20 run 4: half of 28 interventions were at ±1.8 m;
    cars in the next lane on bends fell inside the straight-ahead corridor, while a lead car really on the curved path fell outside it)."""
    from types import SimpleNamespace

    from opbridge.aeb import AebConfig, Cam, obstacles

    cam = Cam(focal=0.5 * 1920 / np.tan(np.radians(35)), width=1920, height=1080, height_m=3.1, pitch_deg=6.5)
    ego = (0.39, 0.49, 0.61, 0.84)
    cfg = AebConfig()

    def det_at(lat_px_frac):  # about 25 m away (box bottom y 0.44), lateral position = fraction of frame width
        cx = 0.5 + lat_px_frac
        return SimpleNamespace(name="car", conf=0.8, xyxy=np.array([(cx - 0.03) * 1920, 0.40 * 1080, (cx + 0.03) * 1920, 0.44 * 1080]))

    d = cam.ground_dist(0.44 * 1080)
    f = cam.focal
    # car 3 m to the right ahead (next lane): outside the straight-ahead corridor
    right = det_at(3.0 * f / d / 1920)
    assert obstacles([right], ego, cam, cfg) == []
    # heading turned right of the camera (arrow +7°): the heading points at that car -> inside the corridor
    assert len(obstacles([right], ego, cam, cfg, heading_deg=7.0)) == 1
    # right bend (curvature +0.012): path bends right -> also inside the corridor; left bend -> not
    assert len(obstacles([right], ego, cam, cfg, curv=0.012)) == 1
    assert obstacles([right], ego, cam, cfg, curv=-0.012) == []
    # car straight ahead: the 2 m extrapolation cap on bends means no curvature pushes a car 25 m straight ahead far out of the corridor
    ahead = det_at(0.0)
    assert len(obstacles([ahead], ego, cam, cfg, curv=0.002)) == 1


def test_aeb_keeps_a_queue_gap_and_remembers_a_hidden_car_ahead():
    """Keep enough distance to the car ahead in a queue, and remember a lead car hidden by our roof that YOLO only sees intermittently for 2 s (2026-11-20: the lead was stopped at 5-7 m, openpilot did not see it
    and wanted to move off -> slowly pushed into it -> the lead driver got out, dragged the player out and attacked)."""
    from opbridge.aeb import Aeb, AebConfig, Obstacle

    a = Aeb(AebConfig())
    car = lambda gap: [Obstacle("car", 0.8, gap, 0.0, "width", (0.4, 0.4, 0.6, 0.6))]  # noqa: E731
    a.observe(0.0, car(7.0))
    assert a.update(0.0, 1.5) == "cut"  # 7 m: no throttle (the old 6 m threshold would not act)
    a.observe(1.0, [])  # YOLO missed it in this frame
    assert a.update(1.0, 1.5) == "cut"  # seen a moment ago -> remembered
    assert a.update(2.5, 1.5) == ""  # not seen for 2 s -> released
    a.observe(3.0, car(3.5))
    assert a.update(3.0, 1.0) == "brake"  # brake to a stop within 4 m
    b = Aeb(AebConfig())
    b.observe(0.0, car(7.0))
    b.update(0.0, 10.0)
    b.observe(0.4, [])
    assert b.update(1.3, 10.0) == ""  # no memory at high speed (the lead is moving)


def test_stuck_detection_survives_brief_throttle_gaps():
    """When openpilot is stuck the throttle is released every 1-2 s (2026-11-20: 12 s of throttle in front of a rock pile by the river never triggered recovery) -> brief releases do not restart the timer."""
    from opgta6.control.recovery import StuckRecovery

    r = StuckRecovery()
    out = None
    t = 0.0
    while t < 1.2:  # throttle on, not moving
        out = r.update(t, engaged=True, throttle_cmd=0.7, v_est=0.0, k_target=0.0)
        t += 0.05
    assert out is None
    while t < 1.6:  # released for 0.4 s (model asks for -0.5)
        out = r.update(t, engaged=True, throttle_cmd=0.0, v_est=0.0, k_target=0.0)
        t += 0.05
    assert out is None
    while t < r.cfg.stuck_time_s + 0.3:  # throttle again: > stuck_time_s since 0 s -> stuck
        out = r.update(t, engaged=True, throttle_cmd=0.7, v_est=0.0, k_target=0.0)
        t += 0.05
        if out is not None:
            break
    assert out is not None and out.phase == "stop"
    # only a long release (>= 1 s) restarts the timer
    r2 = StuckRecovery()
    for k in range(20):
        r2.update(k * 0.05, engaged=True, throttle_cmd=0.7, v_est=0.0, k_target=0.0)
    for k in range(30):
        r2.update(1.0 + k * 0.05, engaged=True, throttle_cmd=0.0, v_est=0.0, k_target=0.0)
    assert r2.update(2.6, engaged=True, throttle_cmd=0.7, v_est=0.0, k_target=0.0) is None


def test_steering_identifier_recovers_delay_and_gain():
    """Online identification (opbridge/steerid.py): commanded curvature -> a car with 1.1 s delay and 0.5 gain (semi tractor) -> recovers the delay and gain;
    no estimate when the command does not vary or the measurement is only noise."""
    import math

    import numpy as np

    from opbridge.steerid import SteerId

    rng = np.random.default_rng(1)
    sid = SteerId()
    dt, v = 0.05, 4.0
    n = int(30 / dt)
    t = np.arange(n) * dt
    # commands during route following: a steering input every few seconds, varying smoothly
    k_cmd = 0.1 * np.sin(2 * math.pi * t / 7.0) + 0.05 * np.sin(2 * math.pi * t / 2.9 + 1.0)
    lag = int(1.1 / dt)
    k_true = np.concatenate([np.zeros(lag), 0.5 * k_cmd[:-lag]])
    got = False
    for i in range(n):
        yaw = -(k_true[i] * v) + rng.normal(0, 0.01)  # yaw rate left positive, curvature right positive
        sid.add(t[i], k_cmd[i], yaw, v)
        got = sid.update(t[i]) or got
    assert got and sid.lag is not None
    assert abs(sid.lag - 1.1) < 0.15, sid.lag
    assert abs(sid.gain - 0.5) < 0.08, sid.gain

    # command barely moves (straight line) -> no information, no estimate
    s2 = SteerId()
    for i in range(n):
        s2.add(t[i], 0.001, rng.normal(0, 0.05), v)
        s2.update(t[i])
    assert s2.lag is None
    # measured yaw rate unrelated to the command (camera blocked, jumping around) -> correlation too low, no estimate
    s3 = SteerId()
    for i in range(n):
        s3.add(t[i], k_cmd[i], rng.normal(0, 0.3), v)
        s3.update(t[i])
    assert s3.lag is None


def test_smith_predictor_geometry_and_learned_steering_helps_a_slow_truck():
    """Smith predictor: predicts position by integrating the commands sent. Semi tractor (1 s delay, slow steering, only half the full-lock curvature):
    fixed sedan parameters drift far off the route (2026-11-21 real car: full lock about every 6 s); after online identification of delay and gain it tracks the route much more closely."""
    import math
    from collections import deque

    import numpy as np

    from opbridge.steerid import SteerId
    from opbridge.turnassist import (FollowConfig, RouteFollower, curve_effect, predict_path, predict_path_cmds)

    p = np.array([[0.0, 0.0], [10.0, 0.0], [20.0, 0.0]])
    assert np.allclose(predict_path_cmds(p, 2.0, np.zeros(20), 0.05)[1:], [[8.0, 0.0], [18.0, 0.0]])
    # a constant-curvature command = constant-speed arc (consistent with yaw-rate extrapolation)
    a = predict_path_cmds(p, 5.0, np.full(20, 0.04), 0.05)
    b = predict_path(p, 5.0, 0.2, 1.0)
    assert np.allclose(a[-1], b[-1], atol=0.15), (a[-1], b[-1])

    def course():
        pts, h = [np.array([0.0, 0.0])], 0.0

        def straight(L):
            for _ in range(int(L)):
                pts.append(pts[-1] + [math.cos(h), math.sin(h)])

        def arc(R, left):
            nonlocal h
            for _ in range(18):
                h += math.radians(5) * (1 if left else -1)
                pts.append(pts[-1] + R * math.radians(5) * np.array([math.cos(h), math.sin(h)]))

        straight(15); arc(10, False); straight(30); arc(12, True); straight(25); arc(9, True); straight(30)
        arc(11, False); straight(40)
        return np.array(pts)

    def run(adapt: bool) -> float:
        world = course()
        sl = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(world, axis=0).T))])
        q = np.arange(0.0, sl[-1], 0.05)
        lane = np.stack([np.interp(q, sl, world[:, 0]), np.interp(q, sl, world[:, 1])], axis=1)
        f = RouteFollower(FollowConfig())
        sid = SteerId()
        x = y = h = v = k_act = 0.0
        kfrom, devs = 0, []
        cmd = deque([0.0] * 20)  # 1 s pure delay
        yq = deque([0.0, 0.0])  # yaw-rate measurement delay 0.1 s
        for i in range(int(110 / 0.05)):
            t = i * 0.05
            d = world - [x, y]
            c, s_ = math.cos(h), math.sin(h)
            qq = np.stack([d[:, 0] * c + d[:, 1] * s_, -d[:, 0] * s_ + d[:, 1] * c], axis=1)
            kfrom = max(kfrom, int(np.argmin(np.hypot(qq[:, 0], qq[:, 1]))))
            yq.append(v * k_act)
            yr = yq.popleft()
            st, thr, brk = f.step(t, np.vstack([[[0.0, 0.0]], qq[kfrom:]]), v, yaw_rate=yr)
            if adapt:
                sid.add(t, f.effect(st), yr, v)
                if sid.update(t) and sid.lag is not None:
                    f.cfg.predict_s, f.cfg.plant_gain = sid.lag, sid.gain
            cmd.append(-0.5 * f.cfg.k_full * curve_effect(f.cfg.stick_curve, st))  # gain 0.5
            k_act += (cmd.popleft() - k_act) * 0.05 / 0.35
            v = max(0.0, v + (3.0 * thr - 5.0 * brk - 0.3 * (v > 0)) * 0.05)
            x += v * math.cos(h) * 0.05
            y += v * math.sin(h) * 0.05
            h += v * k_act * 0.05
            devs.append(float(np.min(np.hypot(lane[:, 0] - x, lane[:, 1] - y))))
            if kfrom >= len(world) - 3:
                break
        assert kfrom >= len(world) - 3  # finished the whole course
        return float(np.median(devs))

    fixed, learned = run(False), run(True)
    print("median deviation fixed / learned:", fixed, learned)
    assert fixed > 1.0, fixed  # reproduces it: sedan parameters on a semi tractor drift far off
    assert learned < 0.5 * fixed, (fixed, learned)


def test_pursuit_turns_around_when_the_route_is_behind():
    """Route behind the car (needs a U-turn): pure pursuit's 2y/d² is near 0 -> it used to drive straight ahead. Now it steers to full lock toward the target side;
    route_is_behind detects a route point 10 m out lying behind the car (the case of stopping the wrong way on a divided road, 2026-11-21 run 40)."""
    import numpy as np

    from opbridge.turnassist import FollowConfig, RouteFollower, pursuit, route_is_behind

    behind = np.array([[0.0, 0.0], [-3.0, 0.2], [-8.0, 0.3], [-15.0, 0.4]])
    k, brg, _ = pursuit(behind, 6.0)
    assert k > 0.5 and abs(brg) > 150  # directly behind -> full lock left (left U-turn)
    k2, _, _ = pursuit(np.array([[0.0, 0.0], [-2.0, -3.0], [-6.0, -6.0]]), 6.0)
    assert k2 < -0.5  # behind to the right -> full lock right
    ahead = np.array([[0.0, 0.0], [5.0, 0.5], [10.0, 1.0], [15.0, 1.5]])
    assert 0 < pursuit(ahead, 6.0)[0] < 0.1  # ahead: unchanged
    assert route_is_behind(behind) and not route_is_behind(ahead)
    # a sharp corner ahead (about 90° right at 10 m) is not "behind the car"
    corner = np.array([[0.0, 0.0], [4.0, 0.0], [6.0, -2.0], [6.0, -6.0], [6.0, -12.0]])
    assert not route_is_behind(corner)
    # route following: route directly behind -> full lock, slow speed
    f = RouteFollower(FollowConfig())
    for i in range(40):
        st, thr, brk = f.step(i * 0.05, behind, 2.0)
    assert st < -0.9  # stick - (left) at full lock
    assert f.info["v_t"] <= 9.0


def test_route_side_tells_which_way_the_route_goes():
    import numpy as np

    from opbridge.turnassist import route_side

    behind_left = np.array([[0.0, 0.0], [-4.0, 1.0], [-8.0, 3.0], [-12.0, 6.0]])
    behind_right = behind_left * [1.0, -1.0]
    assert route_side(behind_left) > 0.5 and route_side(behind_right) < -0.5
    assert route_side(np.array([[0.0, 0.0], [1.0, 0.0]])) is None  # too short
    assert route_side(None) is None


def test_night_boost_brightens_only_dark_frames():
    import numpy as np

    from opgta6.vision.detector import night_boost

    dark = np.full((36, 64, 3), 20, np.uint8)
    out, boosted = night_boost(dark, 0.6, 35.0)
    assert boosted and out.mean() > 45  # (20/255)^0.6 × 255 ≈ 55
    day = np.full((36, 64, 3), 120, np.uint8)
    out2, boosted2 = night_boost(day, 0.6, 35.0)
    assert not boosted2 and out2 is day
    assert night_boost(dark, 1.0, 35.0)[1] is False  # gamma 1 = off


def test_gain_adapter_converges_to_the_vehicle_gain():
    """Gain correction while openpilot is engaged: the car actually turns 1.5 times what is requested (0.7 s delay) -> the ratio for that speed band converges to about 1.5,
    the stick gets smaller and the actual curvature returns to the requested one; no change when the data carries no information (request nearly constant)."""
    import math

    import numpy as np

    from opbridge.steerid import GainAdapter

    rng = np.random.default_rng(3)
    ga = GainAdapter()
    true_gain, lag_s, dt, v = 1.5, 0.7, 0.05, 10.0
    hist = []
    t = 0.0
    for i in range(int(240 / dt)):
        t = i * dt
        k_req = 0.004 * math.sin(2 * math.pi * t / 6.0) + 0.002 * math.sin(2 * math.pi * t / 2.3)
        # this car: stick sent = request / ratio -> actual curvature = stick × true_gain (delayed by lag_s)
        hist.append((t, k_req / ga.scale(v)))
        j = max(0, len(hist) - 1 - int(lag_s / dt))
        k_act = hist[j][1] * true_gain
        ga.add(t, k_req, -(k_act * v) + rng.normal(0, 0.002), v)
        ga.update(t)
    assert abs(ga.scale(v) - true_gain) < 0.15, ga.scales
    assert ga.n_updates >= 2
    # other speed bands have no data -> they follow the band that learned (2026-12-20, before: stay at 1): a car needs nearly
    # the same ratio at all speeds (67 drives, correlation 0.96-0.98)
    assert all(abs(x - ga.scale(v)) < 0.05 for x in (ga.scales[0], ga.scales[-1])), ga.scales

    ga2 = GainAdapter()
    for i in range(int(60 / dt)):
        ga2.add(i * dt, 0.0005, rng.normal(0, 0.01), v)
        ga2.update(i * dt)
    assert ga2.scales == [1.0] * len(ga2.scales)


def test_aeb_ignores_the_split_semi_cab_with_the_union_ego_box():
    """YOLO splits a semi's cab into upper and lower boxes: using only this frame's lower box as the ego car -> the upper sleeper becomes a lead car at 0 m (run 55).
    Using "this frame ∪ the measured ego box" avoids that; a real lead car showing above our roof line is still detected."""
    from types import SimpleNamespace as NS

    from opbridge.aeb import AebConfig, Cam, obstacles

    W, H = 1920, 1080

    def det(name, b):
        return NS(name=name, conf=0.6, xyxy=(b[0] * W, b[1] * H, b[2] * W, b[3] * H))

    cab = [det("car", (0.441, 0.671, 0.566, 0.872)), det("truck", (0.452, 0.541, 0.550, 0.692))]
    cam = Cam(focal=0.5 * W / 0.7002, width=W, height=H, height_m=3.1, pitch_deg=6.5)
    per_frame = (0.441, 0.671, 0.566, 0.872)
    union = (0.428, 0.503, 0.575, 0.872)
    # lower box only: the upper sleeper is as wide as us, inside the ego box horizontally, box bottom reaching into the ego box -> recognized as the other half of our own vehicle
    assert obstacles(cab, per_frame, cam, AebConfig()) == []
    assert obstacles(cab, union, cam, AebConfig()) == []
    lead = cab + [det("car", (0.47, 0.45, 0.53, 0.515))]
    got = obstacles(lead, union, cam, AebConfig())
    assert len(got) == 1 and got[0].gap_m > 5.0


def test_aeb_ignores_the_bobtail_sleeper_box():
    """2026-11-27 run 23: a semi cab that dropped its trailer; the sleeper box was only 0.72 times the ego box width (threshold 0.75) -> treated as a truck at 0 m,
    and AEB kept braking. The boxes are that frame's actual YOLO output; ego box = the measured occlusion box minus its margins."""
    from types import SimpleNamespace as NS

    from opbridge.aeb import AebConfig, Cam, obstacles

    W, H = 1920, 1080

    def det(name, b):
        return NS(name=name, conf=0.4, xyxy=(b[0] * W, b[1] * H, b[2] * W, b[3] * H))

    cam = Cam(focal=0.5 * W / 0.7002, width=W, height=H, height_m=3.1, pitch_deg=6.5)
    ego = (0.42, 0.605, 0.558, 0.847)
    cab = [det("truck", (0.446, 0.538, 0.545, 0.708)), det("truck", (0.434, 0.656, 0.55, 0.831))]
    assert obstacles(cab, ego, cam, AebConfig()) == []
    # a lead car really hidden by our roof (about 0.58 times as wide) still gets a distance
    hidden_lead = [det("car", (0.45, 0.56, 0.53, 0.63))]
    got = obstacles(hidden_lead, ego, cam, AebConfig())
    assert len(got) == 1


def test_aeb_hidden_truck_keeps_the_ground_distance_seen_a_moment_ago():
    """Run 70: a tanker across the intersection whose bottom was sometimes visible (ground contact ~25 m) and sometimes hidden by our cargo box (width ratio -> 0 m).
    If the same vehicle had a ground-contact distance within 1.5 s, the hidden frames reuse it; if not seen for too long, fall back to the width ratio (conservative)."""
    from types import SimpleNamespace as NS

    from opbridge.aeb import AebConfig, Cam, GroundMemo, obstacles

    W, H = 1920, 1080

    def det(name, b):
        return NS(name=name, conf=0.6, xyxy=(b[0] * W, b[1] * H, b[2] * W, b[3] * H))

    cam = Cam(focal=0.5 * W / 0.7002, width=W, height=H, height_m=3.1, pitch_deg=6.5)
    ego = (0.409, 0.466, 0.622, 0.874)  # box van (measured ego box)
    seen = det("truck", (0.429, 0.389, 0.574, 0.462))  # bottom above the roof line (0.466) -> ground contact point
    hid = det("truck", (0.431, 0.392, 0.572, 0.506))  # bottom hidden by the cargo box -> width ratio
    memo = GroundMemo()
    a = obstacles([seen], ego, cam, AebConfig(), memo=memo, t=10.0)
    assert len(a) == 1 and a[0].how == "ground" and a[0].gap_m > 9.0
    assert obstacles([hid], ego, cam, AebConfig())[0].gap_m < 1.0  # no memory: width ratio gives 0 m
    b = obstacles([hid], ego, cam, AebConfig(), memo=memo, t=11.0)
    assert len(b) == 1 and b[0].how == "ground(seen)" and abs(b[0].gap_m - a[0].gap_m) < 0.01
    c = obstacles([hid], ego, cam, AebConfig(), memo=memo, t=13.0)  # bottom not seen again for 2.5 s
    assert c[0].how == "width"


def test_yellow_line_split_by_our_own_car_is_merged():
    """The user's assisted drive (2026-11-21): double yellow line 1.6 m right of the car, split in two by our own car; the part beside the car falls inside the ego box, the part behind is only 2 m.
    The two parts of the same line are merged to measure its length; a segment only inside the ego box (possibly yellow on our own body) cannot stand alone."""
    import math

    import cv2
    import numpy as np

    from opbridge.wrongway import yellow_lines

    hfov, cam_h, cam_x, pitch = 70.0, 3.1, -9.6, 6.5
    W, H = 1920, 1080
    f = 0.5 * W / math.tan(math.radians(hfov) / 2)
    p = math.radians(pitch)
    R = np.array([[0.0, -1.0, 0.0], [-math.sin(p), 0.0, -math.cos(p)], [math.cos(p), 0.0, -math.sin(p)]])

    def project(xc, y):
        q = R @ np.array([xc - cam_x, y, -cam_h])
        return f * q[0] / q[2] + W / 2, f * q[1] / q[2] + H / 2

    def frame(y_line, x_from, x_to):
        img = np.full((H, W, 3), 95, np.uint8)
        img[: H // 3] = (200, 160, 120)
        for x0 in np.arange(x_from, x_to, 0.5):
            quad = [project(x0, y_line + 0.075), project(x0 + 0.5, y_line + 0.075),
                    project(x0 + 0.5, y_line - 0.075), project(x0, y_line - 0.075)]
            cv2.fillConvexPoly(img, np.round(np.array(quad)).astype(np.int32), (40, 185, 225))
        return img

    # the ego box covers the part beside the car (x about -1.5...+7 m projected into the frame); the whole line runs from 4 m behind to 8 m ahead of the car
    u_l, v_lo = project(-1.5, -1.6)
    u_r, v_hi = project(8.0, -1.6)
    ego = (0.39, v_hi / H - 0.01, max(0.62, u_l / W + 0.01), min(0.95, v_lo / H))
    img = frame(-1.6, -4.0, 8.0)
    lines = yellow_lines(img, hfov, cam_h, cam_x, pitch, ego, 0.0)
    assert lines and abs(lines[0].y_m + 1.6) < 0.4 and lines[0].extent_m > 6.0, lines
    assert lines[0].strong
    # only the part inside the ego box (nothing behind the car): ignored
    img2 = frame(-1.6, 0.5, 6.0)
    u0, _ = project(0.5, -1.6)
    assert yellow_lines(img2, hfov, cam_h, cam_x, pitch, (0.30, v_hi / H - 0.05, 0.75, 0.99), 0.0) == []


def test_stored_speed_scale_ignores_a_bad_stretch():
    """2026-12-20: at sunset the scale fell from 0.89 to 0.70 within a minute and was stored; the next drives started 17 % too slow."""
    from opbridge.routeodo import SpeedScaleCalibrator

    def drive(cal, factor, seconds, t0, dist):  # factor: scale that would be right
        for k in range(int(seconds / 0.05)):
            t = t0 + k * 0.05
            dist -= 15.0 * 0.05
            cal.add_est(t, 15.0 / factor * cal.scale)
            if k % 10 == 0:
                cal.add_gt(t, round(dist / 10.0) * 10.0)
        return t0 + seconds, dist

    cal = SpeedScaleCalibrator(0.89)
    t, dist = drive(cal, 0.72, 60.0, 0.0, 30000.0)
    assert cal.scale < 0.77 and cal.keep > 0.84, (cal.scale, cal.keep)  # the running drive follows, the stored value hardly moves
    cal = SpeedScaleCalibrator(0.89)
    drive(cal, 0.72, 1200.0, 0.0, 30000.0)
    assert abs(cal.keep - 0.72) < 0.03, cal.keep  # but a lasting difference (another car) arrives



def test_speed_scale_learns_only_while_the_flow_works():
    """D58 (2026-12-20): the flow was missing most of the time, the estimate came from elsewhere and the windows still moved the flow's
    scale from 0.94 to 1.17; afterwards the speed read 20 % too high whenever the flow did work."""
    from opbridge.routeodo import SpeedScaleCalibrator

    def drive(share: float | None) -> SpeedScaleCalibrator:
        cal, dist = SpeedScaleCalibrator(0.94), 3000.0
        for k in range(20 * 60):
            if share is not None:
                cal.see_flow(k % 10 < 10 * share)
            cal.add_est(k * 0.05, 13.0)  # 15 % below the truth
            dist -= 15.0 * 0.05
            if k % 10 == 0:
                cal.add_gt(k * 0.05, round(dist, -1))
        return cal

    assert drive(0.3).updates == 0 and drive(0.3).scale == drive(0.3).keep == 0.94
    assert drive(0.8).updates >= 3 and drive(0.8).scale > 0.97
    assert drive(None).updates >= 3  # no word about the flow: as before


def test_speed_scale_is_stored_per_profile(tmp_path, monkeypatch):
    """The simulator and GTA each keep their own learned speed scale; the old format {"scale": x} is taken as the GTA value (2026-11-21: the simulator loaded GTA's 0.966)."""
    import json

    from opbridge import routeodo

    st = tmp_path / "speed_scale.json"
    monkeypatch.setattr(routeodo, "STATE", st)
    st.write_text(json.dumps({"scale": 0.9659}))
    assert routeodo.load_scale(1.0, "gta-vcam") == 0.9659
    assert routeodo.load_scale(1.0, "simgta-vcam") == 1.0
    routeodo.save_scale(1.02, "simgta-vcam")
    d = json.loads(st.read_text())
    assert d == {"gta-vcam": 0.9659, "simgta-vcam": 1.02}
    assert routeodo.load_scale(1.0, "gta-vcam") == 0.9659 and routeodo.load_scale(1.0, "simgta-vcam") == 1.02


def test_profiles_publish_their_own_steer_delay():
    """Steering delay, like openpilot's steerActuatorDelay, is a per-"car" parameter: measured delay - 0.2 (openpilot adds that).
    Too large a value makes openpilot turn early and cut into the inner lane (simulator, R30 bend; GTA6 with the old 0.8)."""
    from opbridge.profiles import PROFILES, get

    assert get("gta-vcam").op_env()["OPGTA6_STEER_DELAY_PROFILE"] == "0.55"
    assert get("gta").op_env()["OPGTA6_STEER_DELAY_PROFILE"] == "0.55"
    for name, p in PROFILES.items():
        if p.sim:
            assert float(p.op_env()["OPGTA6_STEER_DELAY_PROFILE"]) == 0.30, name


def test_simulator_and_console_share_no_port():
    """2026-12-28: the simulator's driver listened on the console's telemetry port; a controller tool used for the game took that
    port over and ended two simulator runs. The other way round, a simulator run would have ended a live drive."""
    from opbridge.profiles import PROFILES, SIM_CMD_PORT, SIM_GT_PORT, SIM_TELEM_PORT
    from opgta6.protocol import CMD_PORT, TELEM_PORT

    assert not {CMD_PORT, TELEM_PORT} & {SIM_CMD_PORT, SIM_TELEM_PORT, SIM_GT_PORT}
    for name, p in PROFILES.items():
        assert p.telem_port == (SIM_TELEM_PORT if p.sim else TELEM_PORT), name
    src = (Path(__file__).resolve().parents[1] / "opbridge" / "run.py").read_text()  # importing it needs openpilot
    assert src.count("TelemetryReceiver(") == src.count("TelemetryReceiver(port=self.profile.telem_port") == 1


def test_panorama_sweeps_fill_the_wide_view():
    """120° panorama: one chase frame covers only ~40% of the horizon band; sweeping the camera 35° left and right stitches >= 95%. The canvas only receives real pixels."""
    import math

    from opbridge.panorama import Panorama

    p = Panorama()
    H, W = p.s.height, p.s.width
    elev = np.degrees(np.arctan(-(np.arange(H) + 0.5 - H / 2) / p.f))[:, None] * np.ones((1, W))
    band = (elev >= 0) & (elev <= 12)
    one = p.maps(0.0)[2]
    assert one[band].mean() < 0.6
    u = np.zeros((H, W), bool)
    for phi in (-35.0, 0.0, 35.0):
        u |= p.maps(phi)[2]
    assert u[band].mean() > 0.95 and u[elev < 0].mean() > 0.95
    # camera turned left (phi > 0) -> fills more of the left half of the panorama than the right
    left_gain = (p.maps(35.0)[2] & ~one)[:, : W // 2].mean()
    right_gain = (p.maps(35.0)[2] & ~one)[:, W // 2:].mean()
    assert left_gain > right_gain
    # an update writes only valid pixels and keeps the rest
    src = np.full((1080, 1920, 3), 200, np.uint8)
    canvas = p.update(0.0, src, 0.0)
    assert (canvas[one] == 200).all() and (canvas[~one] == 0).all()
    assert abs(p.fresh_fraction() - one.mean()) < 1e-6
    assert math.isfinite(p.f)


def _run_handoff(ho, t0, t1, *, engaged=True, v=0.0, aeb=True, lane=lambda t: False, can_fire=True, dt=0.05):
    """Simulate [t0, t1) at 20 Hz; return the first handoff as (time, reason), or None."""
    t = t0
    while t < t1:
        r = ho.update(t, engaged, v, aeb, lane(t), can_fire=can_fire)
        if r is not None:
            return t, r
        t += dt
    return None


def test_parked_obstacle_handoff_ignores_lane_flicker():
    """Run 89: an illegally parked van blocked the lane and openpilot saw the lane every few seconds -> the old 25 s timer kept resetting
    and AEB braked for over 2 minutes. Now: even with lanes in sight (possibly a queue) it waits only 60 s."""
    from opbridge.aeb import ParkedObstacleHandoff

    ho = ParkedObstacleHandoff()
    flicker = lambda t: int(t * 10) % 40 < 3  # lane visible for 0.3 s every 4 s
    fired = _run_handoff(ho, 1000.0, 1200.0, lane=flicker)
    assert fired is not None
    t, why = fired
    assert why == "in a lane" and 1060.0 <= t <= 1061.0
    assert ho.keep_route(t + 29.0) and not ho.keep_route(t + 31.0)


def test_parked_obstacle_handoff_no_lane_is_faster():
    """No lanes in sight at all (farm, off-road, blocked in the middle of an intersection): hand over to route following after 25 s."""
    from opbridge.aeb import ParkedObstacleHandoff

    ho = ParkedObstacleHandoff()
    t, why = _run_handoff(ho, 500.0, 600.0)
    assert why == "no lane in sight" and 525.0 <= t <= 526.0


def test_parked_obstacle_handoff_waits_for_queues_and_flaky_aeb():
    """Queueing in a lane (lanes in sight) does not hand over before 60 s; intermittent AEB detection (gaps < 2 s) does not reset the timer;
    no handover while the car is moving, openpilot is not driving, or route following is already active (can_fire=False)."""
    from opbridge.aeb import ParkedObstacleHandoff

    assert _run_handoff(ParkedObstacleHandoff(), 0.0, 59.0, lane=lambda t: True) is None
    ho = ParkedObstacleHandoff()
    t = 0.0
    fired = None
    while t < 40.0 and fired is None:  # AEB drops out for 1 s every 1.5 s (run 16: pushing against a tractor)
        fired = ho.update(t, True, 0.0, (t % 2.5) < 1.5, False)
        t += 0.05
    assert fired == "no lane in sight" and 25.0 <= t <= 26.5
    assert _run_handoff(ParkedObstacleHandoff(), 0.0, 100.0, v=2.0) is None
    assert _run_handoff(ParkedObstacleHandoff(), 0.0, 100.0, engaged=False) is None
    assert _run_handoff(ParkedObstacleHandoff(), 0.0, 100.0, can_fire=False) is None


def test_near_traffic_counts_other_close_vehicles_only():
    """The "is anyone beside us" check before a K-turn (run 93 on the lift bridge: a K-turn in traffic hit a van): our own car and distant cars do not count."""
    from types import SimpleNamespace

    from opbridge.egocar import near_traffic

    def d(name, x0, y0, x1, y1, conf=0.8):
        return SimpleNamespace(name=name, conf=conf, xyxy=np.array([x0 * 1920, y0 * 1080, x1 * 1920, y1 * 1080]))

    ego = (0.40, 0.52, 0.60, 0.84)
    me = d("car", 0.40, 0.52, 0.60, 0.84)
    van_beside = d("truck", 0.00, 0.45, 0.25, 0.80)  # run 93: van in the next lane, box width 0.25
    far_car = d("car", 0.48, 0.40, 0.53, 0.45)  # distant car: narrow and high in the frame
    person = d("person", 0.70, 0.40, 0.75, 0.80)
    assert near_traffic([me, far_car, person], 1920, 1080, ego) == 0
    assert near_traffic([me, van_beside, far_car], 1920, 1080, ego) == 1
    assert near_traffic([van_beside], 1920, 1080, None) == 1
    assert near_traffic([d("car", 0.0, 0.45, 0.25, 0.8, conf=0.2)], 1920, 1080, ego) == 0  # low confidence does not count


def test_door_threat_spots_someone_pulling_the_driver_door():
    from types import SimpleNamespace

    from opbridge.egocar import door_threat

    W, H = 1920, 1080

    def det(name, box, conf=0.8):
        return SimpleNamespace(name=name, conf=conf, xyxy=(box[0] * W, box[1] * H, box[2] * W, box[3] * H))

    ego = (0.40, 0.53, 0.59, 0.84)  # our car (2026-11-27 cycle 63, first frame)
    assert door_threat([det("person", (0.36, 0.56, 0.44, 0.71))], W, H, ego)  # crouching at the driver door
    assert door_threat([det("person", (0.375, 0.51, 0.44, 0.71))], W, H, ego)  # standing at the door (cycle 61)
    assert door_threat([det("person", (0.57, 0.50, 0.64, 0.80))], W, H, ego)  # at the passenger door
    assert not door_threat([det("person", (0.46, 0.58, 0.53, 0.75))], W, H, ego)  # the driver in the rear window
    assert not door_threat([det("person", (0.10, 0.45, 0.14, 0.60))], W, H, ego)  # pedestrian on the sidewalk
    assert not door_threat([det("person", (0.30, 0.40, 0.32, 0.48))], W, H, ego)  # small, far behind the car
    assert not door_threat([det("person", (0.36, 0.56, 0.44, 0.71), conf=0.3)], W, H, ego)  # low confidence
    assert not door_threat([det("person", (0.41, 0.56, 0.47, 0.80))], W, H, ego)  # in the car, near its left edge
    # a motorcycle rider waiting next to the driver door (cycle 75, downtown)
    rider = det("person", (0.281, 0.511, 0.366, 0.722))
    assert not door_threat([rider, det("motorcycle", (0.29, 0.61, 0.35, 0.80), conf=0.5)], W, H, (0.383, 0.485, 0.586, 0.795))
    assert door_threat([rider], W, H, (0.383, 0.485, 0.586, 0.795))  # without the bike it would count


def test_speed_tracker_kickdown_floors_it_only_when_asked_and_below_the_accel_cap():
    from opbridge.actuators import SpeedTrackConfig, SpeedTracker

    st = SpeedTracker(SpeedTrackConfig(kickdown_accel=1.5, kickdown_amax=3.0), throttle_max=0.9)
    thr, brk = st.step(10.0, 2.0, 10.0, 0.05, a_meas=1.0)
    assert thr == 0.9 and brk == 0.0
    st2 = SpeedTracker(SpeedTrackConfig(kickdown_accel=1.5, kickdown_amax=3.0), throttle_max=0.9)
    assert st2.step(10.0, 2.0, 10.0, 0.05, a_meas=3.5)[0] < 0.9  # already pulling hard: back to the PI
    off = SpeedTracker(SpeedTrackConfig(), throttle_max=0.9)  # normal style: no kickdown
    assert off.step(10.0, 2.0, 10.0, 0.05, a_meas=1.0)[0] < 0.9
    mild = SpeedTracker(SpeedTrackConfig(kickdown_accel=1.5), throttle_max=0.9)
    assert mild.step(10.0, 1.0, 10.0, 0.05, a_meas=0.5)[0] < 0.9  # a gentle plan stays gentle
    # close to the cruise speed (the plan ends 2.8 m/s above us): no kickdown, or it overshoots and brakes (cycle 80)
    near = SpeedTracker(SpeedTrackConfig(kickdown_accel=1.5), throttle_max=0.9)
    assert near.step(14.0, 2.0, 14.0, 0.05, a_meas=1.0, v_goal=16.8)[0] < 0.9
    far = SpeedTracker(SpeedTrackConfig(kickdown_accel=1.5), throttle_max=0.9)
    assert far.step(5.0, 2.0, 5.0, 0.05, a_meas=1.0, v_goal=16.0)[0] == 0.9  # launching: floor it


def test_anti_deadzone_maps_small_commands_just_past_the_game_deadzone():
    import pytest

    from opbridge.actuators import anti_deadzone

    assert anti_deadzone(0.0, 0.25) == 0.0  # no steering stays no steering
    assert anti_deadzone(0.02, 0.25) == pytest.approx(0.265)  # a tiny correction lands just past the deadzone
    assert anti_deadzone(-0.02, 0.25) == pytest.approx(-0.265)
    assert anti_deadzone(1.0, 0.25) == pytest.approx(1.0)  # full lock stays full lock
    assert anti_deadzone(1.5, 0.25) == pytest.approx(1.0)
    assert anti_deadzone(0.3, 0.0) == 0.3  # deadzone set to 0 in the game: unchanged
    # monotonic: a larger command never gives a smaller stick
    xs = [i / 100 for i in range(1, 101)]
    ys = [anti_deadzone(x, 0.25) for x in xs]
    assert all(b > a for a, b in zip(ys, ys[1:]))


def test_lane_stick_undoes_the_deadzone_0_curve_before_skipping_the_deadzone():
    """2026-12-19: with the game's deadzone on, the stick responds linearly past it. Sending the curve-corrected stick on top
    made the car turn 2-4x the request for small commands (28 drives; 1.0x with the deadzone at 0)."""
    import pytest

    from opbridge.actuators import ActuatorConfig, ActuatorMapper
    from opgta6.control.lateral import LateralConfig

    curve = [[0.0, 0.0], [0.03, 0.009], [0.10, 0.057], [0.30, 0.227], [1.0, 1.0]]
    m = ActuatorMapper(ActuatorConfig(lateral=LateralConfig(steer_curve=curve), lane_edge_below=0.0))
    for effect in (0.009, 0.057, 0.227, 0.6, 1.0):
        u = m.lat.inverse_curve(effect)  # what steer() returns for this effect
        sent = m.lane_stick(u, 0.25)
        assert (sent - 0.25) / 0.75 == pytest.approx(effect, abs=1e-6)  # what the game makes of it
        assert m.lane_stick(-u, 0.25) == pytest.approx(-sent)
    assert m.lane_stick(0.0, 0.25) == 0.0
    assert m.lane_stick(0.1, 0.0) == 0.1  # deadzone 0 in the game: the curve already fits
    plain = ActuatorMapper(ActuatorConfig(lateral=LateralConfig(steer_curve=[]), lane_edge_below=0.0))
    assert plain.lane_stick(0.1, 0.25) == pytest.approx(0.325)


def test_lane_stick_starts_where_the_car_really_reacts():
    """2026-12-20: the car reacts from about stick 0.220 on (D53-D58; 0.231 was an extrapolation), not from 0.240. Small requests turned 1.3-1.4x, so the learned
    gain left bends at 0.7-0.8x."""
    import pytest

    from opbridge.actuators import ActuatorConfig, ActuatorMapper
    from opbridge.cli import GAME_DEADZONE
    from opgta6.control.lateral import LateralConfig

    curve = [[0.0, 0.0], [0.03, 0.009], [0.10, 0.057], [0.30, 0.227], [1.0, 1.0]]
    real = lambda stick: max(0.0, stick - 0.220) / (1 - 0.220)  # noqa: E731  what the game makes of it
    new = ActuatorMapper(ActuatorConfig(lateral=LateralConfig(steer_curve=curve)))
    old = ActuatorMapper(ActuatorConfig(lateral=LateralConfig(steer_curve=curve), lane_edge_below=0.0))
    for effect in (0.004, 0.009, 0.02, 0.057, 0.12):
        u = new.lat.inverse_curve(effect)
        assert real(new.lane_stick(u, GAME_DEADZONE)) == pytest.approx(effect, abs=1e-6)  # same ratio for small and large
    assert real(old.lane_stick(old.lat.inverse_curve(0.009), GAME_DEADZONE)) / 0.009 > 2.0  # before: twice the request
    assert new.lane_stick(0.1, 0.0) == 0.1  # no deadzone in the game (simulator): nothing to undercut


def test_speed_tracker_backs_off_the_throttle_when_the_car_pulls_too_hard():
    import pytest

    from opbridge.actuators import SpeedTrackConfig, SpeedTracker

    def thr(a_meas, **kw):
        st = SpeedTracker(SpeedTrackConfig(**kw), throttle_max=0.9)
        return st.step(5.0, 2.0, 5.0, 0.05, a_meas=a_meas)[0]

    base = thr(1.0)
    assert base > 0.2
    assert thr(3.5) == pytest.approx(0.5 * base)  # 0.5 m/s^2 over the cap: half the throttle
    assert thr(4.2) == 0.0  # well over: no throttle (openpilot latches "excessive actuation" past 4)
    assert thr(1.0, kickdown_accel=1.5) == 0.9 and thr(3.6, kickdown_accel=1.5) < 0.9  # kickdown obeys the cap too


def test_speed_predictor_adds_the_speed_change_the_camera_has_not_seen_yet():
    import pytest

    from opbridge.actuators import SpeedPredictConfig, SpeedPredictor

    c = SpeedPredictConfig()
    sp = SpeedPredictor(c, dt=0.01)
    for _ in range(600):  # 6 s of steady throttle at 15 m/s: the lag filter has settled
        sp.step(0.8, 0.0, 15.0, 0.01)
    assert sp.corr == pytest.approx((c.alpha * 0.8 - c.beta * 15.0) * c.delay_s, rel=0.02)
    for _ in range(600):  # off the throttle: coasting, the measured speed is still too high
        sp.step(0.0, 0.0, 15.0, 0.01)
    assert sp.corr == pytest.approx(-c.coast * c.delay_s, rel=0.02)
    for _ in range(300):  # hard braking: clamped
        sp.step(0.0, 1.0, 15.0, 0.01)
    assert sp.corr == -c.max_corr
    sp.step(0.0, 1.0, 2.0, 0.01)  # below min_speed: no correction (launches, stuck against a wall)
    assert sp.corr == 0.0
    sp.reset()
    assert sp.corr == 0.0 and sp.buf == []


def test_speed_predictor_stops_the_cruise_surge_on_the_bench():
    import importlib.util
    from pathlib import Path

    p = Path(__file__).resolve().parents[1] / "tools" / "cruise_sim.py"
    spec = importlib.util.spec_from_file_location("cruise_sim", p)
    sim = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(sim)
    from opbridge.actuators import SpeedPredictConfig, SpeedTrackConfig

    flat = {"grade_sd": 0.0, "e2e_rate": 0.0, "seconds": 150.0}
    for alpha, beta in sim.CARS.values():
        off = sim.run(SpeedTrackConfig(), alpha=alpha, beta=beta, **flat)
        on = sim.run(SpeedTrackConfig(), predict=SpeedPredictConfig(), alpha=alpha, beta=beta, **flat)
        assert off["sd"] > 3.0  # the lags make the loop surge (real drives: sd 4.7 km/h)
        assert on["sd"] < 0.5 * off["sd"] and abs(on["mean"] - 60.0) < 2.0


def test_strict_speed_crosscheck_ignores_a_jumpy_odometry():
    from opbridge.state import SpeedCrossCheck

    legacy, strict = SpeedCrossCheck(mode="legacy"), SpeedCrossCheck(mode="strict")
    for cc in (legacy, strict):
        for _ in range(30):  # agreeing samples: ratio odometry/flow = 0.875
            assert cc.check(16.0, 14.0, 0.3) == 16.0
    # a single odometry spike (82 km/h on a steady 58 km/h drive) while the flow is fine
    assert legacy.check(16.0, 22.8, 0.3) != 16.0  # legacy takes the odometry value
    before = strict.rejected  # (the first few frames are rejected while its own history fills up)
    assert strict.check(16.0, 22.8, 0.3) == 16.0  # strict: the odometry jumped against its own last frames
    assert strict.rejected == before + 1
    # odometry with a large own uncertainty is never used
    s2 = SpeedCrossCheck(mode="strict")
    for _ in range(30):
        s2.check(16.0, 14.0, 0.3)
    assert s2.check(30.0, 14.0, 2.5) == 30.0
    # a real flow outlier with a steady, confident odometry is still replaced
    s3 = SpeedCrossCheck(mode="strict")
    for _ in range(30):
        s3.check(16.0, 14.0, 0.3)
    assert abs(s3.check(30.0, 14.0, 0.3) - 16.0) < 0.5
    assert SpeedCrossCheck(mode="off").check(30.0, 14.0, 0.3) == 30.0


def test_speed_fill_never_overrides_flow():
    """2026-12-19: on a sunny highway the odometry read ~5x the true speed for 90 s; legacy replaced the correct flow with it."""
    from opbridge.state import SpeedCrossCheck

    cc = SpeedCrossCheck(mode="fill")
    for _ in range(50):
        assert cc.check(16.0, 12.0, 0.3) == 16.0
    for _ in range(50):
        assert cc.check(3.5, 14.0, 0.3) == 3.5  # flow says slow, odometry says fast: keep the flow
    assert cc.replaced == 0
    # flow drops out: follow the odometry's relative change from the last moments, not its (wrong) scale
    assert abs(cc.check(None, 14.0, 0.3) - 3.5) < 1e-6
    assert abs(cc.check(None, 7.0, 0.3) - 1.75) < 1e-6
    assert cc.check(None, 70.0, 0.3) <= 2 * 3.5 + 1.0  # an odometry spike cannot run away
    assert cc.filled == 3


def test_speed_fill_without_history_or_odometry():
    from opbridge.state import SpeedCrossCheck

    cc = SpeedCrossCheck(mode="fill")
    assert cc.check(None, 14.0, 0.3) is None  # nothing to relate the odometry to yet
    assert cc.check(5.0, None) == 5.0
    for _ in range(30):
        cc.check(0.0, 0.1, 0.3)  # standing still
    assert cc.check(None, 0.1, 0.3) == 0.0
    assert cc.check(None, None) is None


def test_speed_carries_on_while_the_flow_is_mostly_missing():
    """2026-12-20, D54: one flow value in ten, 5-11 m/s at a true 20; the estimate fell from 59 to 41 km/h under throttle."""
    from opbridge.state import SpeedCrossCheck

    cc = SpeedCrossCheck(mode="fill")
    for _ in range(19):
        assert cc.carry_on(16.0, 16.0, 0.36, 0.0, 0.05) is None  # less than a second of history
    for _ in range(14):
        assert cc.carry_on(None, 16.0, 0.36, 0.0, 0.05) is None  # a short gap is the odometry's job
    for i in range(40):
        got = cc.carry_on(6.0 if i % 10 == 0 else None, 16.0, 0.36, 0.0, 0.05)
    assert abs(got - 16.0) < 0.05  # the few wrong flow values do not count; this throttle just keeps the speed
    for _ in range(40):
        got = cc.carry_on(None, 16.0, 0.7, 0.0, 0.05)
    assert 16.1 < got < 16.3  # more throttle: faster (D56: held at 54 km/h, really 75)
    assert cc.carry_on(None, 16.0, 0.0, 0.5, 0.05) < 16.0  # our own brakes slow it down
    assert cc.carry_on(None, 0.1, 0.0, 0.9, 0.2) == 0.0 and cc.carry_on(None, None, 0.0, 0.0, 0.05) is None
    for _ in range(6):
        got = cc.carry_on(9.0, 16.0, 0.0, 0.0, 0.05)
    assert got is None  # the flow is back
    assert all(SpeedCrossCheck(mode=m).carry_on(None, 16.0, 0.0, 0.0, 0.05) is None for m in ("legacy", "strict", "off"))


def test_a_flow_near_zero_under_throttle_counts_as_missing():
    """2026-12-21, D107 at night: the flow read about 0 in half the frames for 6 s at a true ~60 km/h, the estimate sank to 1 m/s at
    the throttle limit; openpilot pushed throttle 0.5 and steered for walking pace, the car left the road. Replayed on 112 drives
    (scratch/op10/speed_doubt.py): dips (true > 8 m/s read below half) 63 -> 32, > 25 % too low 11.6 -> 9.9 %."""
    from opbridge.state import SpeedCrossCheck

    cc = SpeedCrossCheck(mode="fill")
    assert cc.doubt(0.3, 12.0, 0.3, 0.0, True) is None  # on the throttle: the car cannot be that slow
    assert cc.doubt(0.3, 12.0, 0.0, 0.0, True) == 0.3  # coasting: it may be
    assert cc.doubt(0.3, 12.0, 0.3, 0.2, True) == 0.3  # braking: it may be
    assert cc.doubt(0.3, 12.0, 0.3, 0.0, False) == 0.3  # not driving (openpilot off, recovery)
    assert cc.doubt(0.3, 2.0, 0.5, 0.0, True) == 0.3  # moving off: the estimate is too low to judge
    assert cc.doubt(7.0, 12.0, 0.3, 0.0, True) == 7.0  # low, but not that low
    assert cc.doubt(None, 12.0, 0.3, 0.0, True) is None and cc.doubt(0.3, None, 0.3, 0.0, True) == 0.3
    assert cc.doubted == 1
    # D299 (2026-12-24, dawn, downhill): 6.0 m/s at an estimate of 16.4 under throttle was taken and the estimate sank to 44 km/h
    # while the car went 77-90; since then half the estimate is the line (replayed on 282 drives)
    assert cc.doubt(6.0, 16.4, 0.33, 0.0, True) is None
    assert cc.doubt(4.5, 17.6, 0.28, 0.0, True) is None
    assert cc.doubted == 3
    assert all(SpeedCrossCheck(mode=m).doubt(0.3, 12.0, 0.3, 0.0, True) == 0.3 for m in ("legacy", "strict", "off"))


def test_a_negative_flow_under_throttle_is_not_a_standstill():
    """2026-12-25, D349 standing start: a tanker passing on the left made the flow read -8..-13 m/s while the car went 8-11 m/s;
    the estimate was still under 3 m/s, so the values went through and were clamped to 0, openpilot steered for walking pace and
    the car swerved onto the edge line. Replayed on 333 drives (scratch/op10/speed_negflow.py): 6 better, 0 worse."""
    from opbridge.state import SpeedCrossCheck

    cc = SpeedCrossCheck(mode="fill")
    assert cc.doubt(-10.7, 0.4, 0.45, 0.0, True, v_co=4.7, v_co_std=0.24) == 4.7  # moving off: the odometry instead
    assert cc.doubt(-10.7, 0.4, 0.45, 0.0, True) is None  # no fresh odometry: missing
    assert cc.doubt(-10.7, 0.4, 0.45, 0.0, True, v_co=4.7, v_co_std=2.5) is None  # unsteady odometry: missing
    assert cc.doubt(-10.7, 0.4, 0.45, 0.0, True, v_co=-0.3, v_co_std=0.1) == 0.0  # odometry says standing: standing
    assert cc.doubt(-9.0, 12.0, 0.45, 0.0, True, v_co=12.0, v_co_std=0.2) is None  # at speed: missing as before
    assert cc.negs == 5
    assert cc.doubt(-0.5, 0.4, 0.45, 0.0, True, v_co=4.7, v_co_std=0.2) == -0.5  # small negatives: flow noise at rest
    assert cc.doubt(-10.7, 0.4, 0.0, 0.0, True, v_co=4.7) == -10.7  # no throttle (rolling back, reversing): as it is
    assert cc.doubt(-10.7, 0.4, 0.45, 0.2, True, v_co=4.7) == -10.7  # braking
    assert cc.doubt(-10.7, 0.4, 0.45, 0.0, False, v_co=4.7) == -10.7  # not driving (recovery reverses with R3 held)
    assert cc.negs == 5
    assert all(SpeedCrossCheck(mode=m).doubt(-10.7, 0.4, 0.45, 0.0, True, v_co=4.7) == -10.7 for m in ("legacy", "strict", "off"))


def _route_guard_run(true_v, est_v, seconds=20.0, misread=None, jump_at=None, a_pedals=lambda t: 0.0):
    """Feeds 20 Hz estimates and 2 Hz route distances (10 m steps, like the km display); returns (guard, [(t, floor)])."""
    from opbridge.routeodo import RouteSpeedGuard

    g, d, out = RouteSpeedGuard(), 5000.0, []
    for i in range(int(seconds * 20)):
        t = i * 0.05
        d -= true_v(t) * 0.05
        g.add_est(t, est_v(t), a_pedals(t))
        if i % 10 == 0:
            x = round(d / 10.0) * 10.0
            if jump_at is not None and t >= jump_at:
                x += 900.0
            g.add_gt(t, misread(i // 10, x) if misread else x)
        out.append((t, g.floor(t)))
    return g, out


def test_route_speed_guard_catches_an_estimate_that_is_far_too_low():
    g, out = _route_guard_run(lambda t: 17.0, lambda t: 3.0)
    first = next(t for t, f in out if f is not None)
    assert first < 5.0 and abs(out[-1][1] - 17.0) < 2.0 and g.activations == 1


def test_route_speed_guard_helps_on_the_motorway():
    # D44 (2026-12-20): true 18.5 m/s, estimate 14 for seconds without usable flow -> steered too little, ran along the guard rail
    g, out = _route_guard_run(lambda t: 18.5, lambda t: 14.0)
    assert g.activations == 1 and all(abs(f - 18.5) < 2.0 for _, f in out if f is not None)  # 10 m steps: +-1.5
    # slow traffic, where the route speed is mostly stop and go: the old, wide limits (4 m/s) still hold
    g, out = _route_guard_run(lambda t: 8.0, lambda t: 4.5)
    assert g.activations == 0
    # an exact estimate never triggers it, whatever the phase of the 10 m steps
    for v in (11.0, 14.0, 17.0, 20.5, 24.0, 28.0):
        g, out = _route_guard_run(lambda t, v=v: v, lambda t, v=v: v)
        assert g.activations == 0, v


def test_route_speed_guard_stays_out_of_the_way():
    # ordinary scale error (12 %): may step in since 2026-12-20, but must end up closer to the truth than the estimate was
    g, out = _route_guard_run(lambda t: 16.0, lambda t: 14.0)
    assert all(abs(f - 16.0) < 1.5 for _, f in out if f is not None)
    for true_v, est_v in ((lambda t: 5.0, lambda t: 16.0),  # estimate too high: the route cannot prove that
                          (lambda t: min(17.0, 3.0 * t), lambda t: min(17.0, 3.0 * t)),  # pulling away
                          (lambda t: max(0.0, 17.0 - 6.0 * t), lambda t: max(0.0, 17.0 - 6.0 * t)),  # braking hard
                          (lambda t: -8.0, lambda t: 8.0)):  # driving away from the destination
        g, out = _route_guard_run(true_v, est_v)
        assert g.activations == 0 and all(f is None for _, f in out)


def test_route_speed_guard_survives_misreads_and_reroutes():
    # one reading in five loses its decimal point; the estimate is right -> no false alarm
    g, _ = _route_guard_run(lambda t: 16.0, lambda t: 15.5, misread=lambda k, x: x / 100.0 if k % 5 == 3 else x)
    assert g.activations == 0
    g, _ = _route_guard_run(lambda t: 16.0, lambda t: 15.5, jump_at=10.0)  # rerouted: +900 m
    assert g.activations == 0
    # misreads do not hide a real problem either, and it lets go once the estimate recovers
    g, out = _route_guard_run(lambda t: 17.0, lambda t: 3.0 if t < 12 else 16.5, seconds=24.0,
                              misread=lambda k, x: x / 100.0 if k % 7 == 3 else x)
    assert g.activations == 1 and any(f for t, f in out if t < 10) and out[-1][1] is None


def test_route_speed_guard_drops_readings_the_car_cannot_have_reached():
    """2026-12-20, D54: 2530, 2920, 2910, 2510, 2, 2490, 2, 2460 m within 3 s; the guard let go and needed 7 s to come back."""
    from opbridge.routeodo import RouteSpeedGuard

    g, lost = RouteSpeedGuard(), 0
    for i in range(400):
        t = i * 0.05
        g.add_est(t, 8.0)
        if i % 8 == 0:
            d = round((5000.0 - 20.0 * t) / 10.0) * 10.0
            g.add_gt(t, {30: d + 400.0, 31: d + 400.0, 34: 2.0, 36: 2.0, 38: d + 200.0}.get(i // 8, d))
        lost += t > 6.0 and g.floor(t) is None
    assert g.activations == 1 and lost == 0 and abs(g.v_route - 20.0) < 1.5
    for i in range(400, 520):  # a real new route: three readings in a row that fit together
        g.add_est(i * 0.05, 8.0)
        if i % 8 == 0:
            g.add_gt(i * 0.05, 9000.0 - 20.0 * (i - 400) * 0.05)
    assert g.gt[0][1] > 8000.0 and abs(g.v_route - 20.0) < 1.0


def test_route_speed_guard_does_not_hold_the_speed_up_while_we_brake():
    # 2026-12-19 live: the car had all but stopped and the estimate was still held at 33-44 km/h
    from opbridge.state import pedal_decel

    def true_v(t):
        return 16.0 if t < 8.0 else max(0.0, 16.0 + pedal_decel(0.0, 0.12) * (t - 8.0))

    _, out = _route_guard_run(true_v, lambda t: 3.0, seconds=16.0,
                              a_pedals=lambda t: 0.0 if t < 8.0 else pedal_decel(0.0, 0.12))
    late = [f - true_v(t) for t, f in out if f is not None and t > 8.0]
    assert late and max(late) < 2.5
    assert min(f - true_v(t) for t, f in out if f is not None and 4.0 < t <= 8.0) > -2.5


def test_route_floor_rises_and_falls_gently():
    from opbridge.state import MotionEstimator

    m = MotionEstimator()
    t, v = 0.0, []
    for i in range(400):
        t += 0.05
        m.update(t, 3.0, 0.0)
        est = m.apply_floor(17.0 if i < 200 else None, 0.05)  # the readings stop after 10 s
        assert est == pytest.approx(3.0, abs=0.01)  # the estimate itself stays untouched
        v.append(m.m.v)
    step = [b - a for a, b in zip(v[5:], v[6:])]
    assert max(step) <= 3.0 * 0.05 + 1e-6 and min(step) >= -2.0 * 0.05 - 1e-6
    assert v[199] == pytest.approx(17.0) and v[210] > 15.0 and v[-1] == pytest.approx(3.0, abs=0.01)


def test_route_floor_never_lowers_the_speed():
    from opbridge.state import MotionEstimator

    m = MotionEstimator()
    for i in range(100):
        m.update(0.05 * (i + 1), 15.0, 0.0)
        m.apply_floor(9.0, 0.05)
    assert m.m.v == pytest.approx(15.0, abs=0.01)


def _aeb_run(cars, v=5.0, dt=0.1):
    """cars = [(gap, box half-width, box centre x)] every dt; returns the mode after each detection."""
    from opbridge.aeb import Aeb, Obstacle

    a, out = Aeb(), []
    for i, (gap, hw, cx) in enumerate(cars):
        a.observe(i * dt, [Obstacle("car", 0.8, gap, 0.2, "ground", (cx - hw, 0.5 - hw, cx + hw, 0.5 + hw))])
        out.append(a.update(i * dt, v))
    return out


def test_aeb_does_not_brake_for_a_car_that_is_pulling_away():
    # live 2026-12-19: overtaken, the car cuts in 2 m ahead and leaves; AEB braked to a standstill
    modes = _aeb_run([(2.0, 0.080, 0.5), (3.0, 0.074, 0.5), (4.4, 0.067, 0.5), (6.0, 0.060, 0.5), (8.0, 0.054, 0.5)])
    assert modes[:2] == ["brake", "brake"] and modes[2:] == ["cut", "cut", "cut"]


def test_aeb_still_brakes_when_the_car_is_not_really_pulling_away():
    assert _aeb_run([(3.0, 0.06, 0.5)] * 6)[-1] == "brake"  # stopped lead, we are close
    assert set(_aeb_run([(7.5 - 0.4 * i, 0.05 + 0.004 * i, 0.5) for i in range(10)])) == {"brake"}  # closing in
    # the distance grows (measurement switches from width to ground contact) but the car does not get any smaller
    assert _aeb_run([(2.0, 0.06, 0.5), (4.5, 0.06, 0.5), (6.5, 0.06, 0.5), (7.0, 0.06, 0.5)])[-1] == "brake"
    assert _aeb_run([(1.5, 0.080, 0.5), (2.2, 0.074, 0.5), (3.0, 0.068, 0.5), (3.8, 0.062, 0.5)])[-1] == "brake"  # < 4 m
    # it leaves, then another car appears close by, or the same one brakes in front of us -> brake again at once
    away = [(2.0, 0.080, 0.5), (3.0, 0.074, 0.5), (4.4, 0.067, 0.5), (6.0, 0.060, 0.5)]
    assert _aeb_run([*away, (5.0, 0.07, 0.75)])[-2:] == ["cut", "brake"]
    assert _aeb_run([*away, (5.2, 0.064, 0.5)])[-2:] == ["cut", "brake"]


def test_people_behind_our_windscreen_are_not_on_foot_while_looking_back():
    from types import SimpleNamespace

    from opbridge.egocar import on_foot

    W, H = 1920, 1080

    def person(x0, y0, x1, y1):
        return SimpleNamespace(name="person", conf=0.8, xyxy=np.array([x0 * W, y0 * H, x1 * W, y1 * H]))

    # real boxes of 2026-12-19: R3 held during a reverse recovery, the car body itself was not detected
    seated = [person(0.336, 0.701, 0.471, 0.980), person(0.512, 0.674, 0.692, 0.976)]
    assert not on_foot(seated, W, H, looking_back=True)
    assert on_foot(seated, W, H)  # camera behind the car: as before
    # the player really outside during a recovery (shapes measured in recordings): standing, close to the camera, knocked down
    for box in ((0.40, 0.13, 0.638, 0.99), (0.45, 0.53, 0.496, 0.80), (0.40, 0.01, 0.606, 1.0), (0.33, 0.50, 0.67, 0.76)):
        assert on_foot([person(*box)], W, H, looking_back=True)
    assert on_foot([*seated, person(0.45, 0.30, 0.55, 0.95)], W, H, looking_back=True)  # someone standing in front counts
