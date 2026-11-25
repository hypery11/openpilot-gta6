"""opbridge：影格放進 openpilot 緩衝的幾何、遮罩，以及 actuators 對應。"""

from pathlib import Path

import numpy as np

from opbridge.actuators import ActuatorConfig, ActuatorMapper, PedalConfig
from opbridge.frames import FramePacker, nv12_info


def test_nv12_info_matches_openpilot_1928x1208():
    # 值取自 openpilot 建置時 compile_warp 的參數：--frame 1928,1208,2048,1216,608,4804608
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
    assert Y[64, 4] == 250  # 來源左上角 → 緩衝 (4, 64)
    assert Y[0, 0] == 16 and Y[63, 500] == 16  # 上方補邊 = 黑
    assert Y[64 + 300, 4 + 100] == y[300, 100]
    # 遮罩：來源 (0.36..0.64, 0.48..0.58) → Y 填 110、UV 填 128
    x0, y0, x1, y1 = fp.mask_px
    assert Y[64 + y0 + 5, 4 + x0 + 5] == 110 and Y[64 + y1 - 1, 4 + x1 - 1] == 110
    assert Y[64 + y0 - 1, 4 + x0 + 5] == y[y0 - 1, x0 + 5]  # 遮罩外不動
    assert UV[(64 + y0) // 2 + 2, 4 + x0 + 4] == 128 and UV[(64 + y0) // 2 - 1, 4 + x0 + 4] == 77
    # 地平線換算：1080p 的 y=315 → 緩衝的 379
    assert fp.src_to_dst(960, 315) == (964, 379)


def test_actuators_steer_sign_curve_and_slew():
    m = ActuatorMapper(ActuatorConfig(stick_slew_per_s=1000.0))
    assert m.steer(0.0, 10.0, 0.016) == 0.0
    right = m.steer(+0.01, 10.0, 0.016)
    assert right > 0  # openpilot 曲率右轉為正 → 搖桿往右（正）
    m2 = ActuatorMapper(ActuatorConfig(stick_slew_per_s=3.0))
    u = m2.steer(-0.2, 3.0, 0.016)  # 大左彎，但每 tick 最多 3 × 0.016
    assert -0.0481 <= u < 0


def test_pedals_mutually_exclusive_and_no_reverse_at_standstill():
    m = ActuatorMapper(ActuatorConfig(pedals=PedalConfig()))
    thr, brk = m.pedals(1.0, 10.0)
    assert thr > 0 and brk == 0
    thr, brk = m.pedals(-2.0, 10.0)
    assert thr == 0 and brk > 0
    assert m.pedals(-2.0, 0.2) == (0.0, 0.0)  # 靜止：L2 會變倒車 → 放開
    assert m.pedals(0.0, 0.1) == (0.0, 0.0)  # 停著不加速：什麼都不踩
    thr, brk = m.pedals(0.05, 10.0)
    assert brk == 0 and abs(thr - (0.06 + 0.035 * 10.0 + 0.08 * 0.05)) < 1e-9  # 巡航：維持油門（隨車速）＋比例加速


def test_imu_vectors_match_locationd_conventions():
    import math

    from opbridge.state import imu_sensor_vectors, rot_pitch

    def to_device(v):  # locationd 的換算
        return np.array([-v[2], -v[1], -v[0]])

    # 靜止、水平：device = [0, 0, -g]；陀螺儀 0
    acc, gyr = imu_sensor_vectors(0.0, 0.0, 0.0, 0.0)
    assert np.allclose(to_device(acc), [0, 0, -9.81]) and np.allclose(gyr, 0)
    # 左轉 r=0.2 rad/s、v=10：比力朝左（y 右 → 負）、device z（下）角速度為負
    acc, gyr = imu_sensor_vectors(0.0, 10.0, 0.2, 0.0)
    d = to_device(acc)
    assert math.isclose(d[1], -2.0) and math.isclose(to_device(gyr)[2], -0.2)
    # 鏡頭往下 9.3°：重力在 device x 上的分量 = −g·sinθ（機身 x 指向前下方）
    th = math.radians(9.3)
    acc, _ = imu_sensor_vectors(0.0, 0.0, 0.0, th)
    d = to_device(acc)
    assert math.isclose(d[0], -9.81 * math.sin(th), rel_tol=1e-9) and math.isclose(d[2], -9.81 * math.cos(th), rel_tol=1e-9)
    # 機身 x 軸在路面座標裡 z 為正（朝下）
    assert rot_pitch(th).T @ np.array([1.0, 0, 0]) @ np.array([0, 0, 1.0]) > 0


def test_motion_estimator_filters_speed_and_integrates():
    from opbridge.state import MotionEstimator

    me = MotionEstimator(median_n=3, max_accel=8.0)
    t = 0.0
    for _ in range(40):
        t += 0.05
        me.update(t, 10.0, 0.0)
    assert abs(me.m.v - 10.0) < 1e-6 and abs(me.m.a) < 0.05
    me.update(t + 0.05, 30.0, 0.0)  # 單發離群值：中位數擋掉
    assert abs(me.m.v - 10.0) < 1e-6
    assert me.m.x > 15.0 and not me.stale(t + 0.1) and me.stale(t + 2.0)



def test_low_speed_lateral_gate():
    m = ActuatorMapper(ActuatorConfig(stick_slew_per_s=1000.0, lat_min_speed=6.0, lat_blend_mps=2.0))
    assert m.steer(0.02, 3.0, 0.01) == 0.0  # 4 m/s 以下：回正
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
        me.update(0.05 * k, None, None)  # 三張光流失效
    me.update(0.20, 6.0, 0.0)  # 0.2 s 內 +1 m/s → 5 m/s²（不是用 0.05 s 算出來的 20）
    assert abs(me.m.a - 5.0) < 1e-6


def test_lane_heading_from_lines_and_edges():
    import math

    from opbridge.state import lane_heading_deg

    xs = list(np.linspace(0, 100, 33))
    straight = [0.0 * x - 1.8 for x in xs]
    right = [0.0 * x + 1.8 for x in xs]
    skew = [math.tan(math.radians(40)) * x for x in xs]  # 車頭偏 40°
    lines = [straight, straight, right, right]
    h, src = lane_heading_deg([xs] * 4, lines, [0.1, 0.5, 0.4, 0.1], [], [], [], x0=9.6)
    assert src == "lane" and abs(h) < 1e-6
    h, src = lane_heading_deg([xs] * 4, [skew] * 4, [0.0, 0.3, 0.3, 0.0], [], [], [], x0=9.6)
    assert src == "lane" and abs(h - 40) < 1e-6
    # 車道線信心太低 → 路緣
    h, src = lane_heading_deg([xs] * 4, [skew] * 4, [0.0, 0.05, 0.05, 0.0], [xs, xs], [straight, right], [0.5, 0.6], x0=9.6)
    assert src == "edge" and abs(h) < 1e-6
    assert lane_heading_deg([xs] * 4, [skew] * 4, [0.0, 0.05, 0.05, 0.0], [xs], [skew], [3.0], x0=9.6) == (None, "none")


def test_launch_throttle_from_standstill():
    m = ActuatorMapper()
    thr, brk = m.pedals(1.0, 0.0)
    assert brk == 0 and thr >= 0.26  # 起步至少 launch_throttle
    thr2, _ = m.pedals(1.0, 5.0)
    assert thr2 < 0.26 + 0.2  # 行進中回到一般前饋


def test_gyro_from_camodo_matches_locationd_device_frame():
    import math

    from opbridge.state import gyro_from_camodo, rot_pitch

    rot = np.array([0.01, -0.02, 0.15])  # calib：右轉 0.15 rad/s
    th = math.radians(9.3)
    gyr, yaw_left = gyro_from_camodo(rot, th)
    device = np.array([-gyr[2], -gyr[1], -gyr[0]])  # locationd 的換算
    assert np.allclose(device, rot_pitch(th) @ rot)  # = locationd 的 rot_device
    assert abs(yaw_left + 0.15) < 1e-12  # 右轉 → 左正偏航率為負


def test_speed_cross_check_replaces_flow_outliers():
    from opbridge.state import SpeedCrossCheck

    cc = SpeedCrossCheck()
    for _ in range(30):
        assert cc.check(10.0, 8.0) == 10.0  # 一致：學到比值 0.8
    assert abs(cc.ratio() - 0.8) < 1e-9
    assert abs(cc.check(3.5, 8.0) - 10.0) < 1e-9  # 光流掉到 3.5 → 改用 8.0 / 0.8
    assert cc.check(None, 8.0) == 10.0  # 光流失效 → 里程計換算
    assert cc.check(10.5, None) == 10.5  # 沒有里程計 → 照用光流


def test_mild_decel_keeps_partial_throttle():
    m = ActuatorMapper()
    thr, brk = m.pedals(-0.5, 8.0)  # 小幅減速：少給油門，不放開（引擎煞車太強）
    assert thr > 0 and brk == 0
    thr2, _ = m.pedals(0.0, 8.0)
    assert thr < thr2
    thr3, brk3 = m.pedals(-3.0, 8.0)  # 超過引擎煞車：踩 L2
    assert thr3 == 0 and brk3 > 0


def test_speed_tracker_converges_on_different_cars():
    from opbridge.actuators import SpeedTracker

    for gain, drag in ((6.0, 0.25), (12.0, 0.1), (5.0, 0.3)):  # 一般、快車、重車（穩態要 R2 0.66）
        tr = SpeedTracker(throttle_max=0.8)
        v, dt = 0.0, 0.05
        vs = []
        for k in range(int(40 / dt)):
            # 像 openpilot 的巡航：離設定車速越遠，計畫加速度越大（上限 +2、下限 −1.5）
            a_tgt = max(-1.5, min(2.0, 0.6 * (10.0 - v)))
            thr, brk = tr.step(v, a_tgt, v, dt)
            a = gain * thr - drag * v - 0.3 - 6.0 * brk
            if v <= 0 and a < 0:
                a = 0.0
            v = max(0.0, v + a * dt)
            vs.append(v)
        assert abs(vs[-1] - 10.0) < 0.3, (gain, drag, vs[-1])
        assert max(vs) < 12.0, (gain, drag, max(vs))  # 超速有限


def test_speed_tracker_brakes_when_far_too_fast_and_never_reverses():
    from opbridge.actuators import SpeedTracker

    tr = SpeedTracker()
    for _ in range(30):  # 計畫要 −2 m/s² 持續 1.5 s，車沒減速 → 參考車速落後 → 踩 L2
        thr, brk = tr.step(10.0, -2.0, 10.0, 0.05)
    assert thr == 0 and brk > 0
    tr.reset()
    assert tr.step(0.0, -1.0, 0.2, 0.05) == (0.0, 0.0)
    tr.reset()
    thr, brk = tr.step(0.0, 1.0, 0.0, 0.05)  # 起步
    assert thr >= 0.26 and brk == 0


def test_virtual_camera_maps_ground_points():
    """來源畫面裡地面點上的亮點，經虛擬相機後出現在虛擬相機投影的位置（地面單應性正確）。"""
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
    """追尾鏡頭裡被自己車身擋住的路面填灰；地平線以上取天空（不填）。"""
    from opbridge.frames import ChaseCam, VCamSpec, VirtualCamera

    vc = VirtualCamera(ChaseCam(), VCamSpec(x_m=1.0, height_m=2.2, pitch_deg=0.0), fill_y=70, temporal=False)
    nv12 = np.full((1620, 1920), 200, np.uint8)
    nv12[1080:] = 128
    buf = np.frombuffer(vc.pack(nv12), np.uint8)
    y = buf[: vc.stride * vc.y_height].reshape(vc.y_height, vc.stride)[:1208, :1928]
    ud, vd = vc.ground_to_dst(9.0, 0.0)  # 虛擬相機前 9 m：追尾鏡頭看過去是自己的車頂
    assert y[int(vd), int(ud)] == 70
    assert y[300, 964] == 200  # 天空
    assert vc.ego_x_m == -1.0


def test_virtual_camera_ego_rect_replaces_boxes():
    """量到的自車框取代 3D 盒子：框外的路面看得到（盒子偏保守、會遮掉車頭前 7–18 m），框內的照樣填灰。"""
    from opbridge.frames import ChaseCam, VCamSpec, VirtualCamera

    vc = VirtualCamera(ChaseCam(), VCamSpec(x_m=1.0, height_m=1.5, pitch_deg=0.0), temporal=False)
    far, near = vc.ground_to_dst(12.0, 0.0), vc.ground_to_dst(5.0, 0.0)
    assert vc.gfill_y[int(far[1]), int(far[0])] and vc.gfill_y[int(near[1]), int(near[0])]  # 盒子：兩點都被擋
    assert vc.ground_to_src(12.0, 0.0)[1] < 0.5 * 1080 < vc.ground_to_src(5.0, 0.0)[1]
    assert vc.set_ego_rect((0.40, 0.50, 0.60, 0.86), background=False)
    assert vc.ego_rect == (0.40, 0.50, 0.60, 0.86) and vc.ego_rect_wanted == vc.ego_rect
    assert not vc.gfill_y[int(far[1]), int(far[0])]  # 12 m：在框上緣之上 → 真實路面
    assert vc.gfill_y[int(near[1]), int(near[0])]  # 5 m：在框裡 → 被車身擋住
    pitch = vc.src_pitch_deg
    assert vc.set_src_pitch(pitch + 1.0, background=False) and vc.ego_rect == (0.40, 0.50, 0.60, 0.86)  # 換俯角不丟框
    assert vc.set_ego_rect(None, background=False) and vc.ego_rect is None and abs(vc.src_pitch_deg - pitch - 1.0) < 1e-9


def test_ego_finder_picks_own_car_and_rejects_outliers():
    from types import SimpleNamespace

    from opbridge.egocar import EgoCarFinder, EgoFinderConfig, pick_ego

    def det(name, conf, x0, y0, x1, y1):
        return SimpleNamespace(name=name, conf=conf, xyxy=np.array([x0 * 1920, y0 * 1080, x1 * 1920, y1 * 1080]))

    cfg = EgoFinderConfig()
    dets = [det("car", 0.9, 0.45, 0.40, 0.55, 0.50),  # 前車（框底在地平線附近）
            det("truck", 0.6, 0.41, 0.52, 0.59, 0.83),  # 自己的車
            det("car", 0.8, 0.05, 0.55, 0.30, 0.95),  # 旁邊車道
            det("person", 0.9, 0.48, 0.60, 0.52, 0.80)]
    r = pick_ego(dets, 1920, 1080, cfg)
    assert r is not None and abs(r[0] - 0.41) < 1e-6 and abs(r[3] - 0.83) < 1e-6
    assert pick_ego(dets[:1], 1920, 1080, cfg) is None
    f = EgoCarFinder(cfg, detector=object())
    for i in range(3):
        f.add(i * 0.5, (0.41, 0.52, 0.59, 0.83))
    assert f.estimate(1.0) is None  # 還不夠多
    f.add(1.5, (0.20, 0.45, 0.62, 0.90))  # 離群（跟旁邊的車框在一起）
    for i in range(4, 8):
        f.add(i * 0.5, (0.41, 0.52, 0.59, 0.83))
    e = f.estimate(4.0)
    assert e is not None and abs(e[0] - 0.39) < 1e-6 and abs(e[1] - 0.49) < 1e-6 and abs(e[3] - 0.85) < 1e-6
    assert f.estimate(40.0) is None  # 太舊
    assert f.changed(e, None) and not f.changed(e, e) and not f.changed(None, e)


def test_profiles_keep_gta_defaults():
    from opbridge import profiles

    env = profiles.get("gta").op_env()
    assert env["OPGTA6_PC_FOCAL"] == "1371.0" and env["OPGTA6_PITCH_DEG"] == "9.30"
    assert env["OPGTA6_RADAR_TO_CAMERA"] == "12.25" and env["OPGTA6_LEAD_MIN_X"] == "14.25"
    v = profiles.get("gta-vcam")
    assert v.op_env()["OPGTA6_PITCH_DEG"] == "0.00" and v.op_env()["OPGTA6_LEAD_MIN_X"] == "0.00"
    assert abs(v.ego_x_m() + 1.0) < 1e-9 and abs(profiles.get("gta").ego_x_m() - 9.6) < 1e-9
    assert profiles.get("simgta").sim_camera() == "chase:h=3.1,back=9.6,pitch=9.3,hfov=70"


def test_sim_camera_override():
    from opgta6.sim.camera import CameraSpec

    s = CameraSpec.by_name("chase:h=3.1,back=9.6,pitch=9.3,hfov=70")
    assert (s.mode, s.height, s.forward, s.pitch_deg, s.hfov_deg) == ("chase", 3.1, -9.6, 9.3, 70.0)
    assert CameraSpec.by_name("hood").mode == "hood"


def test_virtual_camera_temporal_fill():
    """被車身擋住的路面：第一張用前方路面往後平移補（不留灰色一塊），之後依自車運動用前幾張補。"""
    from opbridge.frames import ChaseCam, VCamSpec, VirtualCamera

    nv12 = np.full((1620, 1920), 200, np.uint8)
    nv12[1080:] = 128

    def gray_in_fill(vc, buf):
        y = np.frombuffer(buf, np.uint8)[: vc.stride * vc.y_height].reshape(vc.y_height, vc.stride)[:1208, :1928]
        return int(np.sum(y[vc.gfill_y] == 70))

    vc = VirtualCamera(ChaseCam(), VCamSpec(x_m=1.0, height_m=1.5, pitch_deg=0.0), fill_y=70)
    n_fill = int(vc.gfill_y.sum())
    assert n_fill > 0
    assert gray_in_fill(vc, vc.pack(nv12, None)) < 0.01 * n_fill  # 第一張：預先補好
    for _ in range(10):  # 往前開 10 × 1 m：維持補好的狀態
        b = vc.pack(nv12, (1.0, 0.0))
    assert gray_in_fill(vc, b) < 0.01 * n_fill
    no = VirtualCamera(ChaseCam(), VCamSpec(x_m=1.0, height_m=1.5, pitch_deg=0.0), fill_y=70, temporal=False)
    for _ in range(3):
        b = no.pack(nv12, (1.0, 0.0))
    assert gray_in_fill(no, b) == n_fill  # 關掉時間補洞：只填灰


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
    # 遠方車：底看得到 → 地面幾何，約 29 m
    far = obstacles([det("car", 0.8, 0.47, 0.40, 0.53, 0.45)], ego, cam, cfg)
    assert len(far) == 1 and far[0].how == "ground" and 25 < far[0].gap_m < 34
    # 近車：底被自己的車頂擋住 → 寬度比；寬度 = 自己車寬的 0.5 → 大約在 2 × 車尾距離 → 很近
    w = 0.5 * (0.61 - 0.39)
    near = obstacles([det("car", 0.8, 0.5 - w / 2, 0.40, 0.5 + w / 2, 0.56)], ego, cam, cfg)
    assert len(near) == 1 and near[0].how == "width" and near[0].gap_m < 3.5
    # 旁邊車道、自己的車、隔壁車道並排的車（底看得到但比自己車頭還近）→ 不算
    assert obstacles([det("car", 0.8, 0.02, 0.45, 0.18, 0.60)], ego, cam, cfg) == []
    assert obstacles([det("truck", 0.7, 0.62, 0.48, 1.00, 0.99)], ego, cam, cfg) == []
    assert obstacles([det("car", 0.8, 0.59, 0.75, 1.00, 0.998)], ego, cam, cfg) == []  # 右後方，框稍微和自己重疊
    assert obstacles([det("person", 0.4, 0.47, 0.57, 0.50, 0.64)], ego, cam, cfg) == []  # 後車窗裡的玩家自己
    # 左車道並排超車的皮卡：框底被擋到自己車頂高度，但中心在自己的車框外 → 不是正前方被擋住的車
    beside = obstacles([det("truck", 0.7, 0.15, 0.44, 0.38, 0.62)], ego, cam, cfg)
    assert all(o.how != "width" for o in beside)
    assert obstacles([det("car", 0.9, 0.40, 0.50, 0.60, 0.84)], ego, cam, cfg) == []
    # 決策：近車 → 煞車；停著時不按 L2（GTA 會倒車）；條件消失後維持 hold_s
    a = Aeb(cfg)
    a.observe(10.0, near)
    assert a.update(10.0, 5.0) == "brake" and a.pedals(0.5, 0.0, 5.0) == (0.0, cfg.brake)
    assert a.pedals(0.5, 0.0, 0.0) == (0.0, 0.0)
    a.observe(10.1, [])
    assert a.update(10.2, 5.0) == "brake" and a.update(11.0, 5.0) == ""
    a.observe(11.0, far)
    assert a.update(11.0, 4.0) == ""  # 29 m、4 m/s → 不介入
    assert a.update(11.0, 13.0) == "cut"  # 47 km/h：29 m < 13 × 2.6 → 收油
    assert a.update(13.0, 13.0) == ""  # 偵測太舊（YOLO 卡住）→ 不介入


def test_speed_filter_respects_pedal_physics():
    from opbridge.state import SpeedFilter, accel_bounds

    # 煞車中光流說車速往上跳（追尾鏡頭彈簧臂、沒紋理的路面）→ 估計不能往上
    f = SpeedFilter(median_n=1, max_accel=8.0)
    f.update(12.0, 0.0)
    for i in range(1, 11):
        v = f.update(22.0, i * 0.05, accel_bounds(0.0, 0.3))
    assert v <= 12.0 + 0.3 * 0.5 + 1e-6
    # 真的在煞車：跟得上減速（L2 0.3 的上限 −6.25 m/s²，GTA 實際約 −4）
    for i in range(11, 41):
        v = f.update(4.0, i * 0.05, accel_bounds(0.0, 0.3))
    assert v < 4.5
    # 給油 0.3：上限 4 m/s²、減速最多 2（阻力）；不知道踏板（沒在開）→ ±max_accel
    assert accel_bounds(0.3, 0.0) == (-2.0, 4.0)
    # 輕踩煞車時光流說車速瞬間掉光（實測 11.7 → 0.8 km/h／0.6 s）→ 估計只能照輕煞的減速度往下
    h = SpeedFilter(median_n=1, max_accel=8.0)
    h.update(3.25, 0.0)
    for i in range(1, 13):
        v = h.update(0.2, i * 0.05, accel_bounds(0.0, 0.13))
    assert v > 3.25 - 4.2 * 0.6 - 1e-6 and v > 0.6
    # 重踩煞車（L2 0.7）：最多 −9，照樣跟得上
    assert accel_bounds(0.0, 0.7)[0] == -9.0
    g = SpeedFilter(median_n=1, max_accel=8.0)
    g.update(10.0, 0.0)
    assert abs(g.update(20.0, 0.1) - 10.8) < 1e-6


def test_virtual_camera_fill_fades_when_stopped_but_not_when_moving():
    """停著時補洞區的殘影（例：已經開走的前車）會淡化成路面顏色；開動時（補洞一直有新路面推進來）不淡化。"""
    from opbridge.frames import ChaseCam, VCamSpec, VirtualCamera

    def run(dx):
        vc = VirtualCamera(ChaseCam(pitch_deg=6.4), VCamSpec(x_m=1.0, height_m=1.5, pitch_deg=0.0),
                           ego_rect=(0.386, 0.494, 0.619, 0.836))
        nv12 = np.full((1620, 1920), 100, np.uint8)
        nv12[1080:] = 128
        vc.pack(nv12)
        x0, y0, x1, y1 = vc.roi
        cx = (x0 + x1) // 2
        vc.comp_y[y1 - 120:y1 - 40, cx - 100:cx + 100] = 230  # 補洞裡的亮塊（殘影）
        for _ in range(60):  # 3 s @ 20 Hz
            buf = np.frombuffer(vc.pack(nv12, (dx, 0.0)), np.uint8)
        y = buf[: vc.stride * vc.y_height].reshape(vc.y_height, vc.stride)
        return float(y[y1 - 80, cx]), float(y[vc.band[0] + 2, cx])

    still, road = run(0.0)
    assert abs(still - road) < 10, (still, road)  # 3 s 後殘影幾乎消失
    moving, _ = run(0.0001)  # 幾乎沒動：一樣淡化
    assert abs(moving - road) < 15
    fast, _ = run(0.5)  # 10 m/s：補洞內容是剛推進來的路面，不淡化（亮塊被推走，這裡看的是不淡化的路徑）
    assert fast >= 95  # 沒有被拉到別的顏色（路面本身 100）


def test_speed_scale_calibrator_learns_from_route_distance():
    from opbridge.routeodo import CalibConfig, SpeedScaleCalibrator

    cal = SpeedScaleCalibrator(1.0, CalibConfig())
    v_true, t, dist = 13.0, 0.0, 3000.0
    scales = []
    for k in range(int(120 / 0.05)):  # 2 分鐘，20 Hz 估計、2 Hz 導航距離（10 m 一格）
        t = k * 0.05
        dist -= v_true * 0.05
        cal.add_est(t, v_true / 1.14 * cal.scale)  # 光流低估 14%，乘上目前學到的比例
        if k % 10 == 0:
            s = cal.add_gt(t, round(dist / 10.0) * 10.0)
            if s is not None:
                scales.append(s)
    assert len(scales) >= 6 and abs(cal.scale - 1.14) < 0.04, (scales, cal.scale)
    # 導航重算（距離突然跳 400 m）：那個窗口作廢，比例不亂跳
    before = cal.scale
    for k in range(int(30 / 0.05)):
        t2 = t + k * 0.05
        dist -= v_true * 0.05
        cal.add_est(t2, v_true / 1.14 * cal.scale)
        if k % 10 == 0:
            cal.add_gt(t2, round((dist + (400 if k > 200 else 0)) / 10.0) * 10.0)
    assert abs(cal.scale - before) < 0.05
    # OCR 偶發讀錯（每 7 筆一次 5→9）：丟掉那一筆，照樣學得到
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
    # 停著（估計里程 < 60 m）：不更新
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

    ta = TurnAssist()  # 距離序列都符合車速（濾波器會擋掉和車速對不上的跳變）
    assert ta.update(0.0, TurnInstr("left", 120.0), 0.0, 11.0, True) == ""  # 太遠
    assert ta.update(5.0, TurnInstr("left", 65.0), 0.0, 11.0, True) == "approach" and ta.cruise_kph == 15.0
    # 接近中不打方向燈（openpilot 收到方向燈 = 轉彎意圖，實測模型會在路口前就轉、開上人行道）
    assert ta.blinker is None
    # GPS 20 m、18 m：還沒到（小地圖上看得到轉角也一樣）
    assert ta.update(9.0, TurnInstr("left", 20.0), 0.0, 10.0, True) == "approach"
    assert ta.update(9.5, TurnInstr("left", 18.0), 0.0, 4.0, True, corner_m=15.0) == "approach"
    # GPS 12 m 但小地圖上看不到往左的轉角（OCR 讀錯？）→ 不轉
    assert ta.update(11.0, TurnInstr("left", 12.0), 0.0, 4.0, True, corner_m=None) == "approach"
    # GPS ≤ 12 m、小地圖上有往左的轉角 → 循線過彎（openpilot 解除、這時才打方向燈）
    assert ta.update(11.5, TurnInstr("left", 11.0), 0.0, 4.0, True, corner_m=12.0) == "manual"
    assert ta.blinker == "left" and ta.manual and ta.cruise_kph is None
    # 左轉：車頭（左正）轉了 70°、前方路線對正、看得到車道 → 冷卻
    assert ta.update(13.0, None, math.radians(70), 3.0, False, route_dir=4.0, lane_ok=True) == "cooldown"
    assert ta.blinker is None and not ta.manual
    assert ta.update(19.0, TurnInstr("right", 300.0), 0.0, 8.0, True) == ""  # 冷卻結束
    # GPS 距離還遠（OCR 讀錯、或前面還有別的彎）→ 小地圖上有轉角也不觸發
    tb = TurnAssist()
    tb.update(0.0, TurnInstr("right", 60.0), 0.0, 6.0, True)
    assert tb.update(1.0, TurnInstr("right", 55.0), 0.0, 6.0, True, corner_m=8.0) == "approach"
    # 沒接合 → 立刻歸零
    ta3 = TurnAssist()
    ta3.update(0.0, TurnInstr("left", 40.0), 0.0, 6.0, True)
    assert ta3.update(1.0, TurnInstr("left", 34.0), 0.0, 6.0, False) == "" and ta3.blinker is None
    # 指示消失太久 → 放棄；直行／靠左行駛指示不觸發
    ta4 = TurnAssist()
    ta4.update(0.0, TurnInstr("left", 60.0), 0.0, 6.0, True)
    assert ta4.update(5.0, None, 0.0, 6.0, True) == ""
    assert TurnAssist().update(0.0, TurnInstr("other", 10.0), 0.0, 5.0, True) == ""
    assert TurnAssist().update(0.0, TurnInstr("left", 10.0, "keep"), 0.0, 5.0, True) == ""
    # OCR 偶發讀錯（69 m 讀成 1 m）不打斷接近階段；連續兩筆一致的跳變才當新指示
    ta6 = TurnAssist()
    ta6.update(0.0, TurnInstr("left", 69.0), 0.0, 8.0, True)
    assert ta6.phase == "approach"
    assert ta6.update(0.5, TurnInstr("left", 1.0), 0.0, 8.0, True, corner_m=None) == "approach" and ta6.dist > 50
    assert ta6.update(1.0, TurnInstr("left", 61.0), 0.0, 8.0, True) == "approach" and abs(ta6.dist - 61.0) < 1e-6
    # 小地圖轉角：路線直走 10 m 後右轉 → 右轉角 ≈ 10 m；左轉角 None
    xs = np.arange(0.0, 11.0, 1.0)
    route = np.vstack([np.stack([xs, np.zeros_like(xs)], axis=1), [[10.0, -1.0], [10.0, -2.0], [10.0, -3.0]]])
    cr = corner_ahead(route, "right")
    assert cr is not None and abs(cr - 10.0) < 0.01 and corner_ahead(route, "left") is None
    assert corner_ahead(route[:8], "right") is None  # 轉角還在看不到的地方


def test_keep_assist_changes_lanes_until_outermost():
    from opbridge.navinstr import TurnInstr
    from opbridge.turnassist import KeepAssist

    k = KeepAssist()
    keep_r = TurnInstr("right", 200.0, "keep")
    assert k.update(0.0, keep_r, 15.0, True, outer_gap=5.0, lc_state=0) == "signal" and k.blinker == "right"
    assert k.torque(0.2) < -1200 and k.torque(0.8) == 0  # 往右輕推（負），0.5 s 後放開
    assert k.update(1.0, keep_r, 15.0, True, 5.0, lc_state=2) == "changing"
    assert k.update(5.0, keep_r, 15.0, True, 1.5, lc_state=0) == "settle" and k.changes == 1 and k.blinker is None
    assert k.update(8.5, keep_r, 15.0, True, 1.5, 0) == "hold"  # 已在最外側
    assert k.update(9.0, None, 15.0, True, 1.5, 0) == ""  # 指示結束
    # 太慢（< 35 km/h）或太近 → 不換；靠左 → 往左推（正）
    k2 = KeepAssist()
    assert k2.update(0.0, TurnInstr("left", 200.0, "keep"), 8.0, True, 5.0, 0) == ""
    assert k2.update(1.0, TurnInstr("left", 200.0, "keep"), 12.0, True, 5.0, 0) == "signal" and k2.torque(1.1) > 1200
    assert KeepAssist().update(0.0, TurnInstr("right", 20.0, "keep"), 15.0, True, 5.0, 0) == ""
    assert KeepAssist().update(0.0, TurnInstr("right", 200.0, "turn"), 15.0, True, 5.0, 0) == ""  # 路口轉彎不是這個


def test_hud_digit_ocr_reads_all_labelled_samples():
    import cv2

    from conftest import require_file
    from opbridge import hudocr

    require_file(hudocr.DATA, "private HUD digit captures")
    require_file(hudocr.TEMPLATES, "HUD digit templates (python -m opbridge.hudocr build)")
    ok, n = hudocr.evaluate(verbose=False)
    assert n >= 30 and ok == n  # 留一法
    for p in sorted(hudocr.DATA.glob("*.png")):
        kind, label, _ = p.stem.split("_")
        r = hudocr.read_number(cv2.imread(str(p), cv2.IMREAD_GRAYSCALE), 200 if kind == "turn" else 215)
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
    # openpilot 解除了（engaged=False）也繼續轉；目標方位回到 ±12° 內、車頭轉了 ≥ 35° → 轉完
    assert ta.update(7.0, TurnInstr("right", 0.0), -0.5, 2.5, False, route_dir=40.0) == "manual"
    assert ta.update(7.6, TurnInstr("right", 0.0), -0.3, 2.5, False, route_dir=5.0) == "manual"  # 還沒轉夠 35°
    assert ta.update(8.0, TurnInstr("right", 0.0), -1.2, 2.5, False, route_dir=10.0, lane_ok=True) == "cooldown"
    # 轉完但看不到車道（路口中間）→ 繼續循線開（exit），看得到車道 1 s 才交回
    td = to_manual("right", -1.0)
    assert td.update(8.0, TurnInstr("right", 0.0), -1.2, 2.5, False, route_dir=10.0) == "exit"
    assert td.manual and td.blinker is None and td.active
    assert td.update(9.0, None, -1.2, 3.0, False, lane_ok=True) == "exit"
    assert td.update(9.5, None, -1.2, 3.0, False, lane_ok=False) == "exit"  # 斷了 → 重新計時
    assert td.update(10.0, None, -1.2, 3.0, False, lane_ok=True) == "exit"
    assert td.update(11.1, None, -1.2, 3.0, False, lane_ok=True) == "cooldown" and "lane found" in td.last_event
    # 停在路口、看不到車道 → 循線慢慢開（exit），太久沒看到車道就放棄
    te = TurnAssist()
    assert te.start_crawl(0.0, "no lane") and te.phase == "exit" and te.side is None
    assert not te.start_crawl(1.0, "again")
    assert te.update(21.0, None, 0.0, 2.0, False) == "exit"  # 20 s 還在循線（以前 20 s 就停下來，每 20 s 停一次）
    assert te.update(46.0, None, 0.0, 2.0, False) == "cooldown"
    # 逾時保護：轉太久 → 繼續循線等車道，再太久 → 放棄
    tc = to_manual("left", 1.0)
    assert tc.update(21.0, None, 0.0, 3.0, False, route_dir=-80.0) == "exit"
    assert tc.update(67.0, None, 0.0, 3.0, False) == "cooldown"


def test_pursuit_steers_toward_the_route_ahead():
    import numpy as np

    from opbridge.turnassist import pursuit

    straight = np.array([[x, 0.0] for x in np.arange(4, 30, 1.0)])
    k, brg, d = pursuit(straight, 8.0)
    assert abs(k) < 1e-6 and abs(brg) < 1e-6 and 7.9 < d < 9.1
    # 前方 10 m 處右轉（y 往負）：目標點在右前方 → 曲率負（右轉）、方位正
    right = np.array([[x, 0.0] for x in np.arange(4, 11, 1.0)] + [[10.0, -y] for y in np.arange(1, 15, 1.0)])
    k, brg, d = pursuit(right, 12.0)
    assert k < -0.05 and brg > 30
    assert pursuit(None, 8.0) is None and pursuit(np.zeros((1, 2)), 8.0) is None


def test_engage_switch_double_press_and_driver_override():
    from opgta6 import protocol as P
    from opbridge.engage import EngageSwitch

    f = EngageSwitch()
    up, create = P.Pad(), P.Pad(buttons=P.BTN_SHARE)
    # 單按一下不會開；0.6 s 內按兩下才開
    assert f.update(0.0, create) is None and f.update(0.1, up) is None and not f.armed
    assert f.update(1.0, create) is None and f.update(1.1, up) is None  # 隔太久：重新算第一下
    assert f.update(1.4, create) == "engage" and f.armed
    f.update(1.5, up)
    # 開著時按住 Create 不算駕駛接手；搖桿小幅度（低於門檻）也不算
    assert f.update(2.0, create) is None and f.update(2.4, create) is None and f.armed
    f.update(2.5, up)
    assert f.update(3.0, P.Pad(lx=2000)) is None and f.update(3.5, P.Pad(lx=2000)) is None and f.armed
    # 踩煞車 0.25 s → 關閉
    assert f.update(4.0, P.Pad(l2=200)) is None
    assert f.update(4.3, P.Pad(l2=200)) == "disengage" and not f.armed and "brake" in f.last_event
    # 再按兩下開、按兩下關
    for t, pad in ((5.0, create), (5.1, up), (5.2, create)):
        ev = f.update(t, pad)
    assert ev == "engage" and f.armed
    f.update(5.3, up)
    f.update(6.0, create)
    f.update(6.1, up)
    assert f.update(6.3, create) == "disengage" and not f.armed
    assert f.update(7.0, None) is None  # 沒有遙測：不變



def test_turn_assist_does_not_turn_twice_on_a_stale_instruction():
    from opbridge.navinstr import TurnInstr
    from opbridge.turnassist import TurnAssist

    ta = TurnAssist()
    ta.update(0.0, TurnInstr("right", 40.0), 0.0, 5.0, True)
    ta.update(0.5, TurnInstr("right", 28.0), 0.0, 4.0, True)
    ta.update(3.0, TurnInstr("right", 12.0), 0.0, 3.0, True, None, route_dir=80.0, corner_m=9.0)
    assert ta.phase == "manual"
    assert ta.update(5.0, TurnInstr("right", 0.0), -1.4, 3.0, False, None, route_dir=4.0, lane_ok=True) == "cooldown"
    # 冷卻中 openpilot 還沒接回來（engaged=False）→ 冷卻不能被重設
    assert ta.update(5.2, TurnInstr("right", 0.0), -1.4, 3.0, False) == "cooldown"
    # 冷卻結束，GTA 還顯示「右轉 0 公尺」（剛轉完的那個）→ 不要再轉一次
    assert ta.update(11.0, TurnInstr("right", 0.0), -1.4, 5.0, True) == ""
    assert ta.update(12.0, TurnInstr("right", 0.0), -1.4, 5.0, True) == ""
    # 換成下一個指示（左轉 80 m）→ 正常處理
    assert ta.update(14.0, TurnInstr("left", 60.0), -1.4, 8.0, True) == "approach"



def test_route_follower_keeps_the_lane_offset_and_slows_for_the_corner():
    import math

    import numpy as np

    from opbridge.turnassist import (FollowConfig, RouteFollower, curve_effect, heading_change_ahead, lane_line_offset,
                                     offset_path)

    def line(r_line: float) -> np.ndarray:
        """世界座標的導航線：車子左邊 2 m、往前 15 m 後右轉 90°（線的轉彎半徑 r_line），再直走 20 m。"""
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
        k = int(np.argmin(np.hypot(q[:, 0], q[:, 1])))  # 小地圖只畫車子前面的路線：從最近點開始，前面補自車點
        return np.vstack([[[0.0, 0.0]], q[k:]])

    world = line(10.0)  # 車道半徑 8 m（實測低速滿舵曲率約 0.14 → 半徑 7 m 是極限）
    route0 = ego(world, 0.0, 0.0, 0.0)
    off = lane_line_offset(route0)
    assert off is not None and abs(off - 2.0) < 0.05
    path = offset_path(route0, -off)  # 保持在線的右邊 2 m（原本的車道）
    near = path[(path[:, 0] > 3) & (path[:, 0] < 10)]
    assert np.all(np.abs(near[:, 1]) < 0.05)
    assert heading_change_ahead(path, 2.0, 12.0) < 5.0 and heading_change_ahead(path, 2.0, 40.0) > 80.0
    assert offset_path(route0, 8.0) is not None  # 往內偏超過轉彎半徑：去掉往回折的點

    # 閉環（運動學車、搖桿 → 曲率線性、轉向一階延遲 0.2 s）：沿車道的平行線轉過路口
    lane = offset_path(np.vstack([[[0.0, 0.0]], world]), -2.0)
    sl = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(lane, axis=0).T))])
    q = np.arange(0.0, sl[-1], 0.05)  # 加密：量到路徑（線段）的距離，不是到頂點
    lane = np.stack([np.interp(q, sl, lane[:, 0]), np.interp(q, sl, lane[:, 1])], axis=1)
    # 這裡測轉角幾何與減速；植體沒有純延遲 → 關掉 Smith 預估（它照 0.7 s 的實車延遲補償，會補過頭）
    f = RouteFollower(FollowConfig(smith=False))
    x = y = h = 0.0
    v, k_act, worst, t = 0.0, 0.0, 0.0, 0.0
    v_ts = []
    for i in range(int(25 / 0.05)):
        t = i * 0.05
        p = offset_path(ego(world, x, y, h), -2.0)
        st, thr, brk = f.step(t, p, v)
        if "v_t" in f.info:
            v_ts.append((x, f.info["v_t"]))
        k_cmd = -f.cfg.k_full * curve_effect(f.cfg.stick_curve, st)  # 搖桿 +右 → 曲率（左正）：低速實測曲線
        k_act += (k_cmd - k_act) * 0.05 / 0.2
        v = max(0.0, v + (3.0 * thr - 5.0 * brk - 0.3 * (v > 0)) * 0.05)
        x += v * math.cos(h) * 0.05
        y += v * math.sin(h) * 0.05
        h += v * k_act * 0.05
        if x > 2.0:  # 參考路徑前 2.5 m 被 offset_path 裁掉了（起點在 x ≈ 1）
            worst = max(worst, float(np.min(np.hypot(lane[:, 0] - x, lane[:, 1] - y))))
        if y < -14.0:
            break
    assert y < -10.0, (x, y)  # 轉過去、上了新的路
    assert abs(math.degrees(h) + 90.0) < 12.0, math.degrees(h)
    assert worst < 0.6, worst  # 不切到人行道、不開到對向
    assert min(vt for _, vt in v_ts) <= 9.0 and max(vt for xx, vt in v_ts if xx < 3.0) >= 12.0  # 直路 13、轉角 9 km/h
    # 路線斷了：先沿用 1 s，之後方向回正、煞停
    f2 = RouteFollower()
    for i in range(20):
        st, _, _ = f2.step(i * 0.05, offset_path(ego(world, 12.0, 0.0, 0.0), -2.0), 3.0)
    assert st > 0.05  # 前面就是右轉
    assert f2.step(1.2, None, 3.0)[0] > 0.05
    for i in range(1, 60):
        st2, thr2, brk2 = f2.step(1.2 + i * 0.05, None, 3.0)
    assert abs(st2) < 0.1 and thr2 == 0.0 and brk2 > 0 and f2.info.get("lost")
    assert f2.step(5.0, None, 0.2)[2] == 0.0  # 停住了就放開 L2（靜止時 L2 = 倒車）


def test_arrow_heading_rotates_route_into_the_car_frame():
    import numpy as np

    from opbridge.navinstr import rotate_route

    # 車頭在鏡頭右邊 30°（轉彎時鏡頭落後）：鏡頭正前方 10 m 的點，在車頭看來偏左 30°
    p = rotate_route(np.array([[10.0, 0.0]]), 30.0)[0]
    assert abs(np.degrees(np.arctan2(p[1], p[0])) - 30.0) < 1e-6 and abs(np.hypot(*p) - 10.0) < 1e-9



def test_aeb_does_not_treat_a_far_car_above_our_roof_as_hidden():
    from types import SimpleNamespace

    from opbridge.aeb import AebConfig, Cam, obstacles

    # 2026-11-20 實車：停在路口，前方約 10 m 斜停的 SUV 框底只比自己車頂低 0.3% → 被當成「被擋住」、用寬度比算成 0.1 m，
    # AEB 一直煞車。框形狀正常（看得到輪子）→ 要用著地點算（約 21 m 外 → 間距 ~9 m）
    W, H = 1920, 1080
    cam = Cam(focal=1371.0, width=W, height=H, height_m=3.1, pitch_deg=6.5)
    ego = (0.372, 0.536, 0.582, 0.87)

    def det(box, name="car", conf=0.86):
        return SimpleNamespace(name=name, conf=conf, xyxy=(box[0] * W, box[1] * H, box[2] * W, box[3] * H))

    obs = obstacles([det(ego, conf=0.87), det((0.395, 0.406, 0.524, 0.539))], ego, cam, AebConfig())
    assert len(obs) == 1 and obs[0].how == "ground" and obs[0].gap_m > 6.0, obs
    # 真的被擋住的近車：只看得到車頂和後窗（框很扁），框底在自己車頂線 → 寬度比，很近
    obs = obstacles([det(ego, conf=0.87), det((0.38, 0.47, 0.58, 0.537))], ego, cam, AebConfig())
    assert len(obs) == 1 and obs[0].how == "width" and obs[0].gap_m < 3.0, obs
    # 框底明顯在車頂以下（被擋住）→ 寬度比。同寬的前車在自己車頭前方，看起來約 0.55–0.6 倍寬（0.12 / 0.21）
    obs = obstacles([det(ego, conf=0.87), det((0.42, 0.45, 0.54, 0.60))], ego, cam, AebConfig())
    assert len(obs) == 1 and obs[0].how == "width", obs
    # 跟自己的車一樣寬、完全在自車框範圍內、框底伸進自車框：自己車子的另一半（聯結車被切成兩截），不算前車
    obs = obstacles([det(ego, conf=0.87), det((0.40, 0.45, 0.56, 0.60))], ego, cam, AebConfig())
    assert obs == [], obs



def test_arrow_heading_handles_the_light_minimap_theme():
    """白天小地圖是亮色主題：箭頭變成白色圓裡的深色「➤」（夜間是深色圓裡的白色）。兩種都要讀得出方向。"""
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
    assert not on_foot([car], W, H)  # 在車裡：正中央是自己的車
    driver = det("person", (0.45, 0.50, 0.55, 0.78))  # 後車窗裡的駕駛：在自己的車框裡，腳比車底高
    assert not on_foot([driver, car], W, H)  # 後車窗裡看得到駕駛也算在車裡
    assert not on_foot([det("person", (0.05, 0.40, 0.15, 0.95))], W, H)  # 路邊的行人
    # 第七十七輪：重生在大貨車前面——人站在車前（腳在 0.98、貨車底在 0.75）、而且偏右（cx 0.71）→ 步行
    truck = det("truck", (0.26, 0.15, 0.60, 0.75))
    assert on_foot([det("person", (0.64, 0.30, 0.78, 0.98)), truck], W, H)
    assert on_foot([person, car], W, H)  # 人的腳（0.95）比車底（0.86）更近：站在車子前面
    # 2026-11-22 跨海大橋：騎機車（機車框只有 6% 寬、在人的正下方）→ 不是步行；旁邊停著的機車不算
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
    """modeld 每張 ~34 ms：兩張擠在一起就會跳號 → cameraOdometry invalid → commIssue。慢了也不能追趕連送。"""
    from opbridge.frames import SendPacer

    p = SendPacer(0.048)
    t, gaps = 0.0, []
    # 每張處理時間忽快忽慢（含一次 120 ms 的卡頓）
    for proc in [0.016, 0.016, 0.120, 0.010, 0.010, 0.030, 0.016]:
        t += proc
        t += p.wait_s(t)
        gaps.append(p.sent(t))
    assert gaps[0] == 0.0
    assert all(g >= 0.048 - 1e-9 for g in gaps[1:]), gaps
    assert abs(gaps[3] - 0.048) < 1e-9  # 卡頓之後不追趕：下一張照樣隔 48 ms


def test_lead_veto_drops_only_unconfirmed_seam_leads(tmp_path):
    """虛擬相機補洞區接縫被當成「跟我們同速、前方 ~11 m 的車」：YOLO 沒看到就否決；YOLO 看到、或是停著的真車就不否決。"""
    import time

    from opbridge.leadveto import LeadVeto, write_veto

    lv = LeadVeto()
    seam = (11.5, 0.4, 5.0, 0.8)  # x, y, v, prob
    # YOLO 新鮮、路徑上沒東西：0.4 s 後才否決
    assert lv.update(0.0, seam, 5.0, 0.0, None) == 0.0
    assert lv.update(0.3, seam, 5.0, 0.3, None) == 0.0
    mx = lv.update(0.5, seam, 5.0, 0.5, None)
    assert abs(mx - 14.5) < 1e-9 and lv.count == 1
    # YOLO 在 8 m 處看到一台車 → 前車是真的，立刻解除
    assert lv.update(0.6, seam, 5.0, 0.6, 8.0) == 0.0
    # 停著的真車（我們 5 m/s、前車 0）→ 不是接縫
    for t in (1.0, 1.5, 2.0):
        assert lv.update(t, (11.0, 0.0, 0.0, 0.9), 5.0, t, None) == 0.0
    # 遠處的前車（30 m）、低機率的前車、YOLO 結果太舊 → 不否決
    for t in (3.0, 3.5, 4.0):
        assert lv.update(t, (30.0, 0.0, 5.0, 0.9), 5.0, t, None) == 0.0
    for t in (5.0, 5.5, 6.0):
        assert lv.update(t, (11.0, 0.0, 5.0, 0.2), 5.0, t, None) == 0.0
    for t in (7.0, 7.5, 8.0):
        assert lv.update(t, seam, 5.0, t - 1.0, None) == 0.0
    # 檔案格式：openpilot 的 opgta6_veto.py 讀 "<monotonic> <max_x>"
    p = str(tmp_path / "veto")
    write_veto(14.5, p)
    t, x = open(p).read().split()
    assert abs(float(x) - 14.5) < 1e-9 and abs(time.monotonic() - float(t)) < 1.0


def test_autopitch_corrects_within_bounds_and_resets():
    """路面坡度 → 俯角修正：靜止 2 s 窗口修 −坡度（每次最多 1°）；最多離起始俯角 3°；reset 清掉狀態。
    2026-11-20：走路、坐公車時也在修，6.5° 一路修到 14° 卡住（轎車實際約 5.5°）。"""
    from opbridge.autopitch import AutoPitch

    ap = AutoPitch(6.5)
    assert (ap.lo, ap.hi) == (3.5, 9.5)

    def window(t0, slope, pitch, still=True, n=25, dt=0.1):
        ap.drop()  # 每段從新的窗口開始（run.py 換表後也會先跳過 1 s 的樣本）
        out = None
        for i in range(n):
            r = ap.add(t0 + i * dt, slope, still, pitch)
            out = r if r is not None else out
        return out

    # 假設太大（坡度 +0.8°）→ 往下修 0.8°
    assert abs(window(0.0, 0.8, 6.5) - 5.7) < 1e-9 and ap.state == "correcting" and not ap.at_limit
    # 一直說「還要再加」（坡度為負）→ 每次最多 1°，最後停在上限 9.5、標記 at_limit
    p = 6.5
    for k in range(6):
        r = window(10.0 + 3 * k, -4.0, p)
        p = r if r is not None else p
    assert abs(p - 9.5) < 1e-9 and ap.at_limit
    assert window(40.0, -4.0, 9.5) is None  # 已經在上限：不再換表（舊版每 2 s 重建一次 14 → 14）
    # 收斂
    assert window(50.0, 0.05, 6.0) is None and ap.state == "converged"
    # drop()：累積到一半的窗口作廢 → 要重新累積滿 2 s
    for i in range(15):
        ap.add(60.0 + i * 0.1, 0.8, True, 6.0)
    ap.drop()
    assert ap.add(61.6, 0.8, True, 6.0) is None and len(ap.slopes) == 1
    # reset()：回到 unknown、清掉第一個樣本時間（校正擋接合的 30 s 重新計）
    ap.reset()
    assert ap.state == "unknown" and ap.first_t is None and not ap.slopes and not ap.gave_up
    # 行駛中：4 s 窗口、增益 0.6、每次最多 0.3°
    assert abs(window(70.0, 1.0, 6.5, still=False, n=45) - 6.2) < 1e-9


def test_engage_gas_override_keeps_engaged_only_when_bridge_merges():
    """openpilot／特斯拉：踩油門不解除。bridge 疊加油門（遙測 TEL_GAS_OVERRIDE）時 R2 不算接管；沒有疊加時照舊解除。"""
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
    for i in range(10):  # 1 s 的油門，bridge 有疊加
        assert sw.update(1.0 + 0.1 * i, gas, gas_merged=True) is None
    assert sw.armed
    # 油門＋煞車 → 解除
    for i in range(4):
        ev = sw.update(3.0 + 0.1 * i, P.Pad(l2=200, r2=200), gas_merged=True)
    assert not sw.armed and ev == "disengage" and "brake" in sw.last_event
    # 舊版 bridge（沒有疊加）：油門 = 解除
    sw2 = EngageSwitch()
    press(sw2, 0.0)
    press(sw2, 0.2)
    for i in range(4):
        sw2.update(1.0 + 0.1 * i, gas)
    assert not sw2.armed and "throttle" in sw2.last_event


def test_aeb_vehicle_beside_the_roof_corner_is_not_hidden():
    """2026-11-20 實車：右前方隔壁車道的皮卡，框中心剛好在自己車框邊上、框底比車頂低 3% → 舊規則當成「被擋住」、
    寬度比算成 0 m → 26 km/h 急煞。重疊不到一半 → 用著地點算（在隔壁車道 → 不在路徑上）。"""
    from types import SimpleNamespace

    from opbridge.aeb import AebConfig, Cam, obstacles

    W, H = 1920, 1080
    cam = Cam(focal=1371.0, width=W, height=H, height_m=3.1, pitch_deg=6.5)
    ego = (0.412, 0.529, 0.596, 0.809)

    def det(box, name="truck", conf=0.6):
        return SimpleNamespace(name=name, conf=conf, xyxy=(box[0] * W, box[1] * H, box[2] * W, box[3] * H))

    obs = obstacles([det((0.535, 0.383, 0.666, 0.559))], ego, cam, AebConfig())
    assert all(o.how != "width" for o in obs) and all(o.gap_m > 3.0 for o in obs), obs
    # 正前方被擋住、比自己還寬的卡車（重疊 = 自己的整個車寬）→ 仍然算被擋住、很近
    obs = obstacles([det((0.36, 0.30, 0.65, 0.56))], ego, cam, AebConfig())
    assert len(obs) == 1 and obs[0].how == "width" and obs[0].gap_m < 3.0, obs


def test_speed_scale_ignores_windows_near_the_destination():
    """接近目的地時導航距離減得比實際行駛慢：不學（2026-11-20 量到 0.64 → 比例掉到 0.85 還存檔）。"""
    from opbridge.routeodo import SpeedScaleCalibrator

    cal = SpeedScaleCalibrator(1.0)
    t, d = 0.0, 260.0
    out = []
    for _ in range(140):  # 14 s、10 Hz；估計 10 m/s，導航距離只減 6.4 m/s
        t += 0.1
        cal.add_est(t, 10.0)
        d -= 0.64
        if int(round(t * 10)) % 10 == 0:
            r = cal.add_gt(t, d)
            out.append(r)
    assert all(r is None for r in out) and cal.scale == 1.0, (out, cal.last_info)
    assert "destination" in cal.last_info or "ratio" in cal.last_info


def test_stop_latch_holds_red_light_stop_until_model_wants_to_go():
    """openpilot patch 0008（opgta6_stop.py）：模型把車煞停（紅燈）後，靜止時加速度只有 −0.2 → 舊的模式 3 交給巡航 +2 →
    一點一點蹭進路口（2026-11-20 實測）。鎖住：模型仍說 should_stop 就不加速；模型想走（1 s）、前車開走、45 s 上限 → 放開。"""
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
    # 減速進紅燈（e2e −1.2，是計畫來源）：18 km/h 以上不介入；以下 = 進場保持（e2e 主導）
    for v in (10.0, 8.0, 6.0, 4.0, 2.0, 1.2):
        assert sl.update(t, v, -1.2, False, True, True) == (v < m.APPROACH_V)
        t += 0.5
    # 停住：e2e −0.22、should_stop → 鎖住
    assert sl.update(t, 0.0, -0.22, True, True, True)
    # 等紅燈：should_stop 偶爾閃成 False（不到 1 s）→ 仍然鎖住
    for i in range(200):
        t += 0.05
        assert sl.update(t, 0.0, -0.1, i % 7 != 0, False, True)
    # 綠燈：模型連續 1 s 說不用停 → 放開
    for _ in range(19):
        t += 0.05
        assert sl.update(t, 0.0, 0.05, False, False, True)
    t += 0.11  # 第一個「想走」樣本起 1.01 s
    assert not sl.update(t, 0.0, 0.05, False, False, True)
    # 輕微的減速（沒有到 −0.6）停下來 → 不鎖（避免沒標線的路上幽靈停車一停就是 45 s）
    sl2 = m.StopLatch()
    t = 100.0
    for v in (3.0, 2.0, 1.0, 0.5):
        sl2.update(t, v, -0.3, False, True, True)
        t += 0.5
    assert not sl2.update(t, 0.0, -0.25, True, True, True)
    # 前車開走 → 放開；上限 45 s → 放開；沒接合 → 不鎖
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
    # T 字路口（2026-11-20）：模型煞到 8 km/h 後只要 −0.13，車還在滾 → 仍由 e2e 主導（舊規則交給巡航 +2 → 衝過路口）
    sl5 = m.StopLatch()
    sl5.update(500.0, 6.0, -1.1, False, True, True)
    assert sl5.update(501.0, 2.3, -0.13, False, False, True)
    assert sl5.update(503.0, 2.0, -0.10, False, False, True)
    assert not sl5.update(503.5, 2.0, 0.4, False, False, True)  # 模型要加速 → 放手
    assert not sl5.update(506.0, 2.0, -0.10, False, False, True)  # 4 s 沒有再刻意煞車 → 放手
    assert not sl5.update(506.5, 9.0, -0.5, False, False, True)  # 快（32 km/h）：照模式 3 原本的規則


def test_aeb_high_speed_brake_needs_openpilot_lead_confirmation():
    """高速（> 8 m/s）時 AEB 急煞要 openpilot 的前車佐證；沒有就只收油。近距離（< 6 m）、低速照舊直接煞。"""
    from opbridge.aeb import Aeb, Obstacle

    o = Obstacle("car", 0.8, 14.0, 1.3, "ground", (0.6, 0.4, 0.7, 0.5))
    a = Aeb()
    a.observe(0.0, [o])
    assert a.update(0.0, 20.0, None) == "cut"  # 72 km/h、14 m、openpilot 沒看到前車 → 只收油
    a = Aeb()
    a.observe(0.0, [o])
    assert a.update(0.0, 20.0, 15.5) == "brake"  # openpilot 也看到 15.5 m 的前車 → 煞
    a = Aeb()
    a.observe(0.0, [o])
    assert a.update(0.0, 20.0, 40.0) == "cut"  # openpilot 的前車在 40 m（另一台）→ 不算佐證
    near = Obstacle("car", 0.8, 4.0, 0.2, "width", (0.45, 0.4, 0.55, 0.56))
    a = Aeb()
    a.observe(0.0, [near])
    assert a.update(0.0, 20.0, None) == "brake"  # 4 m：一律相信自己
    a = Aeb()
    a.observe(0.0, [Obstacle("car", 0.8, 5.0, 0.2, "ground", (0.45, 0.4, 0.55, 0.5))])
    assert a.update(0.0, 5.0, None) == "brake"  # 低速（18 km/h）：照舊


def test_virtual_camera_yaw_points_the_view_along_the_car_heading():
    """彎道裡追尾鏡頭落後車頭 δ（小地圖箭頭，右正）：pack(yaw_deg=δ) 後，沿車頭方向 30 m 的地面點出現在輸出畫面的
    正中央（沒補償時偏右 f·tanδ）。距離列不變（純旋轉）。"""
    import math

    from opbridge.frames import ChaseCam, VCamSpec, VirtualCamera

    vc = VirtualCamera(ChaseCam(), VCamSpec(x_m=1.0, height_m=2.2, pitch_deg=0.0), temporal=False)
    for d in (6.0, -8.0):
        a = math.radians(d)
        gx, gy = 30.0 * math.cos(a), -30.0 * math.sin(a)  # 車頭往右偏 δ：前方的點在鏡頭座標偏右（y 左正 → 負）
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
        assert abs(u0 - (964 + vc.f * math.tan(a))) < 6, (d, u0)  # 沒補償：偏 f·tanδ
        assert abs(u1 - 964) < 4, (d, u1)  # 補償後：正中央
        assert abs(v1 - vc.ground_to_dst(30.0, 0.0)[1]) < 6
    # 小於 0.2° 不做（省 4 ms）：結果和 0 完全一樣
    nv12 = np.random.default_rng(0).integers(0, 255, (1620, 1920), dtype=np.uint8)
    assert vc.pack(nv12, yaw_deg=0.1) == vc.pack(nv12, yaw_deg=0.0)


def test_arrow_heading_luma_matches_bgr():
    """NV12 亮度平面版的箭頭讀數和 BGR 版一致（虛擬相機偏航補償每兩張畫面讀一次，不轉整張 BGR）。夜間／白天主題都測。"""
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
            y = (16 + y.astype(np.float32) * 219.0 / 255.0).round().astype(np.uint8)  # video range，像 rpbridge 的 NV12
            a, b = arrow_heading(bgr), arrow_heading_luma(y)
            assert a is not None and b is not None and abs((a - b + 180) % 360 - 180) < 2.0, (light, deg, a, b)


def test_virtual_camera_billboard_stands_vehicles_upright():
    """地面投影把前車攤平（30 m 外 1.5 m 高的車在虛擬相機只剩 6 成高、車頂落在地平線下）；billboard 把它豎回去：
    車頂、車底出現在虛擬相機投影的列。"""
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
    assert top_ipm > top_bb + 8, (top_ipm, top_bb)  # 沒有 billboard：車頂被壓到低很多


def test_speed_tracker_releases_throttle_when_the_plan_decelerates():
    """2026-11-20 路口：模型要 −1.9 m/s²，追蹤器（積分 ≈ 維持 50 km/h 的油門）卻在油門 0.43 和煞車之間切換、實際只減 1.4。
    計畫明顯減速 → 油門 0；超過 GTA 引擎煞車（約 1.2 m/s²）的部分踩 L2；停著不踩 L2（會倒車）。"""
    from opbridge.actuators import SpeedTracker

    st = SpeedTracker()
    st.i = 0.5  # 已經學到維持巡航的油門
    st.v_ref = 13.0
    thr, brk = st.step(13.0, -1.9, 13.2, 0.01)  # 參考車速只比實際慢 0.2（舊版：照給油門）
    assert thr == 0.0 and 0.05 < brk < 0.2, (thr, brk)
    thr, brk = st.step(13.0, -0.8, 13.0, 0.01)  # 溫和減速：只放油門（引擎煞車就夠）
    assert thr == 0.0 and brk == 0.0, (thr, brk)
    assert st.i == 0.5  # 積分沒被拉掉
    thr, brk = st.step(13.0, -0.2, 13.0, 0.01)  # 幾乎定速：照常用積分維持
    assert thr > 0.3 and brk == 0.0
    st.v_ref = 0.0
    assert st.step(0.0, -1.5, 0.2, 0.01) == (0.0, 0.0)  # 停著：不踩 L2


def test_route_follower_delay_compensation_stops_the_weave():
    """實車搖桿 → 轉起來約 0.6–0.9 s（2026-11-20 紀錄）。純追蹤只看 4–5 m：延遲 0.8 s 的閉環模擬會偏到 2 m、打滿來回。
    延遲補償（從 0.7 s 後的預測位置算）→ 偏不到 0.5 m、出彎直路上不再擺。"""
    import math
    from collections import deque

    import numpy as np

    from opbridge.turnassist import FollowConfig, RouteFollower, curve_effect, offset_path, predict_path

    # predict_path：直線前進 → 路線往後移；左轉中 → 往右轉
    p = np.array([[0.0, 0.0], [5.0, 0.0], [10.0, 0.0]])
    q = predict_path(p, 2.0, 0.0, 1.0)
    assert np.allclose(q[1:], [[3.0, 0.0], [8.0, 0.0]])
    q = predict_path(np.array([[0.0, 0.0], [10.0, 0.0], [20.0, 0.0]]), 5.0, 0.2, 1.0)
    assert q[-1][1] < -1.0  # 車頭已經往左轉 → 原本正前方的點在右邊

    def line():
        xs = np.arange(0.0, 15.0, 1.0)
        a = np.radians(np.arange(0, 91, 5))
        arc = np.stack([15.0 + 10.0 * np.sin(a), 2.0 - 10.0 * (1 - np.cos(a))], axis=1)  # 車道半徑 8 m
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
        f = RouteFollower(FollowConfig(smith=smith))
        x = y = h = v = k_act = worst = 0.0
        cmd = deque([0.0] * 16)  # 0.8 s 純延遲
        for i in range(800):
            t = i * 0.05
            path = offset_path(ego(world, x, y, h), -2.0)
            st, thr, brk = f.step(t, path, v, yaw_rate=v * k_act if use_yaw else None)
            cmd.append(-f.cfg.k_full * curve_effect(f.cfg.stick_curve, st))  # 植體＝低速實測曲線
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
    assert without > 1.0, without  # 重現實車的蛇行
    assert with_comp < 0.6 * without, (without, with_comp)
    assert with_smith < 0.6 * without, (without, with_smith)  # 用送出的指令預測：不需要量偏航率


def test_wrong_way_yellow_line_side_and_recovery():
    """逆向偵測：黃線在車子右邊 = 對向車道（2026-11-20 匝道出口、車道合併後一路逆向，被 NPC 拖下車）。
    合成追尾鏡頭畫面（灰色路面＋地面上的黃線）→ 車身座標的橫向位置；狀態機要持續 1.2 s 才判定、左邊看到黃線 2 s 才解除。"""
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

    def project(xc, y):  # 車身座標的地面點 → 來源像素
        q = R @ np.array([xc - cam_x, y, -cam_h])
        return f * q[0] / q[2] + W / 2, f * q[1] / q[2] + H / 2

    def frame(y_line):
        img = np.full((H, W, 3), 95, np.uint8)
        img[: H // 3] = (200, 160, 120)  # 天空
        for x0 in np.arange(1.0, 40.0, 0.5):  # 15 cm 寬的黃色標線：一段一段畫成四邊形
            quad = [project(x0, y_line + 0.075), project(x0 + 0.5, y_line + 0.075),
                    project(x0 + 0.5, y_line - 0.075), project(x0, y_line - 0.075)]
            cv2.fillConvexPoly(img, np.round(np.array(quad)).astype(np.int32), (40, 185, 225))
        return img

    for y_true in (-2.0, 2.0, -3.8):
        lines = yellow_lines(frame(y_true), hfov, cam_h, cam_x, pitch, None, 0.0)
        assert lines, y_true
        best = min(lines, key=lambda q: abs(q.y_m - y_true))
        assert abs(best.y_m - y_true) < 0.4 and abs(best.angle_deg) < 3.0, (y_true, lines)
    # 車頭相對鏡頭往右 10°（箭頭角 +10）：黃線在鏡頭座標裡的 −2 m 處、平行鏡頭 → 車身座標裡往左斜
    lines = yellow_lines(frame(-2.0), hfov, cam_h, cam_x, pitch, None, 10.0)
    assert lines and all(q.angle_deg > 5.0 for q in lines), lines

    ww = WrongWay()
    right = [YellowLine(-3.5, 0.0, 300)]
    left = [YellowLine(+2.0, 0.0, 300)]
    assert not ww.update(0.0, right) and not ww.update(1.0, right)
    assert ww.update(1.3, right) and ww.last == "right"
    assert ww.update(1.5, []) and ww.update(2.0, left)  # 越線途中：還沒解除
    assert ww.update(3.6, left)  # 左邊看到黃線才 1.6 s
    assert not ww.update(4.1, left)  # 2 s → 回到右邊
    w2 = WrongWay()
    w2.update(0.0, right); w2.update(1.3, right)
    assert w2.update(5.0, []) and w2.update(9.0, [])  # 黃線看不到（彎道、逆光）不能馬上當作回到右邊
    assert w2.update(12.9, []) and not w2.update(13.1, [])  # 從 5.0 起 8 s 都沒看到 → 解除
    assert not ww.update(4.0, [YellowLine(-3.0, 0.0, 300), YellowLine(+2.0, 0.0, 300)])  # 兩邊都有（中央的雙向左轉道）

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
    """GPS 轉彎前 openpilot 正在停（紅燈／停止線／前車）→ 先不接手（循線不看紅綠燈；2026-11-20 清晨紅燈左轉）。
    它要走了（hold=False）才開始循線過彎；停太久（hold_max_s）也照樣開始，不在沒號誌的路口卡死。"""
    from opbridge.navinstr import TurnInstr
    from opbridge.turnassist import TurnAssist

    def approach(side: str) -> TurnAssist:
        ta = TurnAssist()
        ta.update(0.0, TurnInstr(side, 40.0), 0.0, 5.0, True)
        ta.update(0.5, TurnInstr(side, 29.0), 0.0, 4.0, True)
        # 邊煞車邊接近（openpilot 要停：hold）：GPS 11 m、小地圖上有轉角 → 照理要開始轉，但先等
        assert ta.update(6.0, TurnInstr(side, 11.0), 0.0, 3.5, True, corner_m=11.0, hold=True) == "approach"
        assert "waiting" in ta.last_event
        return ta

    ta = approach("left")
    assert ta.update(20.0, TurnInstr("left", 10.0), 0.0, 0.0, True, corner_m=10.0, hold=True) == "approach"  # 紅燈
    assert ta.update(21.0, TurnInstr("left", 10.0), 0.0, 0.5, True, corner_m=10.0, hold=False) == "manual"  # 綠燈
    tb = approach("right")
    assert tb.update(36.5, TurnInstr("right", 10.0), 0.0, 0.0, True, corner_m=10.0, hold=True) == "manual"  # 等了 30 s


def test_aeb_corridor_follows_the_car_heading_and_path_curvature():
    """AEB 走廊沿車頭方向（小地圖箭頭角）、照路徑曲率彎（2026-11-20 第四輪：28 次介入一半在 ±1.8 m，
    彎道上隔壁車道的車被算進直直往前的走廊；真的在彎道路徑上的前車反而在走廊外）。"""
    from types import SimpleNamespace

    from opbridge.aeb import AebConfig, Cam, obstacles

    cam = Cam(focal=0.5 * 1920 / np.tan(np.radians(35)), width=1920, height=1080, height_m=3.1, pitch_deg=6.5)
    ego = (0.39, 0.49, 0.61, 0.84)
    cfg = AebConfig()

    def det_at(lat_px_frac):  # 約 25 m 外（框底 y 0.44）、橫向位置 = 畫面寬度比例
        cx = 0.5 + lat_px_frac
        return SimpleNamespace(name="car", conf=0.8, xyxy=np.array([(cx - 0.03) * 1920, 0.40 * 1080, (cx + 0.03) * 1920, 0.44 * 1080]))

    d = cam.ground_dist(0.44 * 1080)
    f = cam.focal
    # 正前方 3 m 偏右（隔壁車道）的車：直直往前的走廊外
    right = det_at(3.0 * f / d / 1920)
    assert obstacles([right], ego, cam, cfg) == []
    # 車頭相對鏡頭往右偏（箭頭 +7°）：車頭方向就指向那台車 → 在走廊裡
    assert len(obstacles([right], ego, cam, cfg, heading_deg=7.0)) == 1
    # 右彎（曲率 +0.012）：路徑往右彎 → 也在走廊裡；左彎 → 不在
    assert len(obstacles([right], ego, cam, cfg, curv=0.012)) == 1
    assert obstacles([right], ego, cam, cfg, curv=-0.012) == []
    # 正前方的車：彎道時 2 m 的外插上限 → 曲率再大也不會把正前方 25 m 的車推出走廊太多
    ahead = det_at(0.0)
    assert len(obstacles([ahead], ego, cam, cfg, curv=0.002)) == 1


def test_aeb_keeps_a_queue_gap_and_remembers_a_hidden_car_ahead():
    """排隊時離前車要夠遠，被車頂擋住、YOLO 時有時無的前車要記住 2 s（2026-11-20：前車停在 5–7 m，openpilot 沒看到、
    要起步 → 慢慢頂上去 → 前車駕駛下車把主角拖出來打）。"""
    from opbridge.aeb import Aeb, AebConfig, Obstacle

    a = Aeb(AebConfig())
    car = lambda gap: [Obstacle("car", 0.8, gap, 0.0, "width", (0.4, 0.4, 0.6, 0.6))]  # noqa: E731
    a.observe(0.0, car(7.0))
    assert a.update(0.0, 1.5) == "cut"  # 7 m：不給油（舊的 6 m 門檻不會管）
    a.observe(1.0, [])  # YOLO 這一張沒看到
    assert a.update(1.0, 1.5) == "cut"  # 剛剛還看到 → 記住
    assert a.update(2.5, 1.5) == ""  # 2 s 沒再看到 → 放開
    a.observe(3.0, car(3.5))
    assert a.update(3.0, 1.0) == "brake"  # 4 m 內煞停
    b = Aeb(AebConfig())
    b.observe(0.0, car(7.0))
    b.update(0.0, 10.0)
    b.observe(0.4, [])
    assert b.update(1.3, 10.0) == ""  # 高速時不用記憶（前車在動）


def test_stuck_detection_survives_brief_throttle_gaps():
    """openpilot 卡住時油門每隔 1–2 s 放一下（2026-11-20：河邊石堆前給油 12 s 都沒觸發脫困）→ 短暫放開不重新計時。"""
    from opgta6.control.recovery import StuckRecovery

    r = StuckRecovery()
    out = None
    t = 0.0
    while t < 1.2:  # 給油推不動
        out = r.update(t, engaged=True, throttle_cmd=0.7, v_est=0.0, k_target=0.0)
        t += 0.05
    assert out is None
    while t < 1.6:  # 放開 0.4 s（模型要求 −0.5）
        out = r.update(t, engaged=True, throttle_cmd=0.0, v_est=0.0, k_target=0.0)
        t += 0.05
    assert out is None
    while t < 2.0:  # 又給油：從 0 s 起算已經 > 1.5 s → 卡住
        out = r.update(t, engaged=True, throttle_cmd=0.7, v_est=0.0, k_target=0.0)
        t += 0.05
        if out is not None:
            break
    assert out is not None and out.phase == "stop"
    # 放開很久（≥ 1 s）才重新計時
    r2 = StuckRecovery()
    for k in range(20):
        r2.update(k * 0.05, engaged=True, throttle_cmd=0.7, v_est=0.0, k_target=0.0)
    for k in range(30):
        r2.update(1.0 + k * 0.05, engaged=True, throttle_cmd=0.0, v_est=0.0, k_target=0.0)
    assert r2.update(2.6, engaged=True, throttle_cmd=0.7, v_est=0.0, k_target=0.0) is None


def test_steering_identifier_recovers_delay_and_gain():
    """線上辨識（opbridge/steerid.py）：指令曲率 → 延遲 1.1 s、增益 0.5 的車（曳引車）→ 估回延遲、增益；
    指令沒變化、或量到的只有雜訊 → 不亂估。"""
    import math

    import numpy as np

    from opbridge.steerid import SteerId

    rng = np.random.default_rng(1)
    sid = SteerId()
    dt, v = 0.05, 4.0
    n = int(30 / dt)
    t = np.arange(n) * dt
    # 循線時的指令：幾秒一次的轉向，平滑變化
    k_cmd = 0.1 * np.sin(2 * math.pi * t / 7.0) + 0.05 * np.sin(2 * math.pi * t / 2.9 + 1.0)
    lag = int(1.1 / dt)
    k_true = np.concatenate([np.zeros(lag), 0.5 * k_cmd[:-lag]])
    got = False
    for i in range(n):
        yaw = -(k_true[i] * v) + rng.normal(0, 0.01)  # 偏航率左正、曲率右正
        sid.add(t[i], k_cmd[i], yaw, v)
        got = sid.update(t[i]) or got
    assert got and sid.lag is not None
    assert abs(sid.lag - 1.1) < 0.15, sid.lag
    assert abs(sid.gain - 0.5) < 0.08, sid.gain

    # 指令幾乎不動（直線）→ 沒有資訊，不估
    s2 = SteerId()
    for i in range(n):
        s2.add(t[i], 0.001, rng.normal(0, 0.05), v)
        s2.update(t[i])
    assert s2.lag is None
    # 量到的偏航率跟指令無關（鏡頭被擋、亂跳）→ 相關太低，不估
    s3 = SteerId()
    for i in range(n):
        s3.add(t[i], k_cmd[i], rng.normal(0, 0.3), v)
        s3.update(t[i])
    assert s3.lag is None


def test_smith_predictor_geometry_and_learned_steering_helps_a_slow_truck():
    """Smith 預估：照送出的指令積分預測位置。曳引車（延遲 1 s、方向盤慢、滿舵曲率只有一半）：
    固定的轎車參數循線偏很多（2026-11-21 實車：每 6 s 左右打滿），線上辨識延遲、增益之後明顯貼近路線。"""
    import math
    from collections import deque

    import numpy as np

    from opbridge.steerid import SteerId
    from opbridge.turnassist import (FollowConfig, RouteFollower, curve_effect, predict_path, predict_path_cmds)

    p = np.array([[0.0, 0.0], [10.0, 0.0], [20.0, 0.0]])
    assert np.allclose(predict_path_cmds(p, 2.0, np.zeros(20), 0.05)[1:], [[8.0, 0.0], [18.0, 0.0]])
    # 固定曲率的指令 = 等速圓弧（跟偏航率外插一致）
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
        cmd = deque([0.0] * 20)  # 1 s 純延遲
        yq = deque([0.0, 0.0])  # 偏航率量測延遲 0.1 s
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
            cmd.append(-0.5 * f.cfg.k_full * curve_effect(f.cfg.stick_curve, st))  # 增益 0.5
            k_act += (cmd.popleft() - k_act) * 0.05 / 0.35
            v = max(0.0, v + (3.0 * thr - 5.0 * brk - 0.3 * (v > 0)) * 0.05)
            x += v * math.cos(h) * 0.05
            y += v * math.sin(h) * 0.05
            h += v * k_act * 0.05
            devs.append(float(np.min(np.hypot(lane[:, 0] - x, lane[:, 1] - y))))
            if kfrom >= len(world) - 3:
                break
        assert kfrom >= len(world) - 3  # 開完全程
        return float(np.median(devs))

    fixed, learned = run(False), run(True)
    print("median deviation fixed / learned:", fixed, learned)
    assert fixed > 1.0, fixed  # 重現：轎車參數開曳引車偏很多
    assert learned < 0.5 * fixed, (fixed, learned)


def test_pursuit_turns_around_when_the_route_is_behind():
    """路線在車後（要迴轉）：pure pursuit 的 2y/d² 接近 0 → 以前直直往前開。現在往目標那側打滿；
    route_is_behind 判斷 10 m 處的路線點在車後（逆向停在分隔公路上的那種情況，2026-11-21 第四十輪）。"""
    import numpy as np

    from opbridge.turnassist import FollowConfig, RouteFollower, pursuit, route_is_behind

    behind = np.array([[0.0, 0.0], [-3.0, 0.2], [-8.0, 0.3], [-15.0, 0.4]])
    k, brg, _ = pursuit(behind, 6.0)
    assert k > 0.5 and abs(brg) > 150  # 正後方 → 往左打滿（左迴轉）
    k2, _, _ = pursuit(np.array([[0.0, 0.0], [-2.0, -3.0], [-6.0, -6.0]]), 6.0)
    assert k2 < -0.5  # 右後方 → 往右打滿
    ahead = np.array([[0.0, 0.0], [5.0, 0.5], [10.0, 1.0], [15.0, 1.5]])
    assert 0 < pursuit(ahead, 6.0)[0] < 0.1  # 前方照舊
    assert route_is_behind(behind) and not route_is_behind(ahead)
    # 前方的急轉角（10 m 處約 90° 往右）不算「在車後」
    corner = np.array([[0.0, 0.0], [4.0, 0.0], [6.0, -2.0], [6.0, -6.0], [6.0, -12.0]])
    assert not route_is_behind(corner)
    # 循線：路線在正後方 → 方向打滿、慢速
    f = RouteFollower(FollowConfig())
    for i in range(40):
        st, thr, brk = f.step(i * 0.05, behind, 2.0)
    assert st < -0.9  # 搖桿 −（左）打滿
    assert f.info["v_t"] <= 9.0


def test_route_side_tells_which_way_the_route_goes():
    import numpy as np

    from opbridge.turnassist import route_side

    behind_left = np.array([[0.0, 0.0], [-4.0, 1.0], [-8.0, 3.0], [-12.0, 6.0]])
    behind_right = behind_left * [1.0, -1.0]
    assert route_side(behind_left) > 0.5 and route_side(behind_right) < -0.5
    assert route_side(np.array([[0.0, 0.0], [1.0, 0.0]])) is None  # 太短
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
    assert night_boost(dark, 1.0, 35.0)[1] is False  # gamma 1 = 關閉


def test_gain_adapter_converges_to_the_vehicle_gain():
    """openpilot 接合時的增益校正：車子實際轉的是要求的 1.5 倍（延遲 0.7 s）→ 該車速段的比例收斂到約 1.5，
    搖桿變小、實際曲率回到要求的；資料沒資訊（要求幾乎不變）時不動。"""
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
        # 這台車：送出的搖桿 = 要求 / 比例 → 實際曲率 = 搖桿 × true_gain（延遲 lag_s）
        hist.append((t, k_req / ga.scale(v)))
        j = max(0, len(hist) - 1 - int(lag_s / dt))
        k_act = hist[j][1] * true_gain
        ga.add(t, k_req, -(k_act * v) + rng.normal(0, 0.002), v)
        ga.update(t)
    assert abs(ga.scale(v) - true_gain) < 0.15, ga.scales
    assert ga.n_updates >= 2
    # 其他車速段沒資料 → 維持 1
    assert ga.scales[0] == 1.0 and ga.scales[-1] == 1.0

    ga2 = GainAdapter()
    for i in range(int(60 / dt)):
        ga2.add(i * dt, 0.0005, rng.normal(0, 0.01), v)
        ga2.update(i * dt)
    assert ga2.scales == [1.0] * len(ga2.scales)


def test_aeb_ignores_the_split_semi_cab_with_the_union_ego_box():
    """聯結車的車頭被 YOLO 切成上下兩個框：只用這一張挑到的下半框當自車 → 上半臥鋪被當成 0 m 的前車（第五十五輪）。
    用「這一張 ∪ 量到的自車框」就不會；真的前車露在車頂線以上照樣偵測得到。"""
    from types import SimpleNamespace as NS

    from opbridge.aeb import AebConfig, Cam, obstacles

    W, H = 1920, 1080

    def det(name, b):
        return NS(name=name, conf=0.6, xyxy=(b[0] * W, b[1] * H, b[2] * W, b[3] * H))

    cab = [det("car", (0.441, 0.671, 0.566, 0.872)), det("truck", (0.452, 0.541, 0.550, 0.692))]
    cam = Cam(focal=0.5 * W / 0.7002, width=W, height=H, height_m=3.1, pitch_deg=6.5)
    per_frame = (0.441, 0.671, 0.566, 0.872)
    union = (0.428, 0.503, 0.575, 0.872)
    # 只用下半框：上半臥鋪跟自己一樣寬、在自車框範圍內、框底伸進自車框 → 認得出是自己車子的另一半
    assert obstacles(cab, per_frame, cam, AebConfig()) == []
    assert obstacles(cab, union, cam, AebConfig()) == []
    lead = cab + [det("car", (0.47, 0.45, 0.53, 0.515))]
    got = obstacles(lead, union, cam, AebConfig())
    assert len(got) == 1 and got[0].gap_m > 5.0


def test_aeb_hidden_truck_keeps_the_ground_distance_seen_a_moment_ago():
    """第七十輪：路口對面的油罐車，底部時而露出（著地點 ~25 m）、時而被貨箱擋住（寬度比 → 0 m）。
    1.5 s 內同一台量過著地點 → 擋住的那幾張沿用著地點距離；太久沒看過 → 照舊用寬度比（保守）。"""
    from types import SimpleNamespace as NS

    from opbridge.aeb import AebConfig, Cam, GroundMemo, obstacles

    W, H = 1920, 1080

    def det(name, b):
        return NS(name=name, conf=0.6, xyxy=(b[0] * W, b[1] * H, b[2] * W, b[3] * H))

    cam = Cam(focal=0.5 * W / 0.7002, width=W, height=H, height_m=3.1, pitch_deg=6.5)
    ego = (0.409, 0.466, 0.622, 0.874)  # 廂型貨車（量到的自車框）
    seen = det("truck", (0.429, 0.389, 0.574, 0.462))  # 底在車頂線（0.466）上方 → 著地點
    hid = det("truck", (0.431, 0.392, 0.572, 0.506))  # 底被貨箱擋住 → 寬度比
    memo = GroundMemo()
    a = obstacles([seen], ego, cam, AebConfig(), memo=memo, t=10.0)
    assert len(a) == 1 and a[0].how == "ground" and a[0].gap_m > 9.0
    assert obstacles([hid], ego, cam, AebConfig())[0].gap_m < 1.0  # 沒有記憶：寬度比算成 0 m
    b = obstacles([hid], ego, cam, AebConfig(), memo=memo, t=11.0)
    assert len(b) == 1 and b[0].how == "ground(seen)" and abs(b[0].gap_m - a[0].gap_m) < 0.01
    c = obstacles([hid], ego, cam, AebConfig(), memo=memo, t=13.0)  # 2.5 s 沒再看到底部
    assert c[0].how == "width"


def test_yellow_line_split_by_our_own_car_is_merged():
    """使用者的輔助駕駛（2026-11-21）：雙黃線在車右側 1.6 m，被自己的車擋成兩段——車旁那段落在自車框裡、車後那段只有 2 m。
    同一條線的兩段要合併起來算長度；只有自車框裡的線段（可能是自己車身上的黃色）不能單獨成立。"""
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

    # 自車框蓋住車旁那段（x 約 −1.5…+7 m 投影到畫面的範圍）；整條線從車後 4 m 畫到車前 8 m
    u_l, v_lo = project(-1.5, -1.6)
    u_r, v_hi = project(8.0, -1.6)
    ego = (0.39, v_hi / H - 0.01, max(0.62, u_l / W + 0.01), min(0.95, v_lo / H))
    img = frame(-1.6, -4.0, 8.0)
    lines = yellow_lines(img, hfov, cam_h, cam_x, pitch, ego, 0.0)
    assert lines and abs(lines[0].y_m + 1.6) < 0.4 and lines[0].extent_m > 6.0, lines
    assert lines[0].strong
    # 只有自車框裡那段（車後沒有）：不算
    img2 = frame(-1.6, 0.5, 6.0)
    u0, _ = project(0.5, -1.6)
    assert yellow_lines(img2, hfov, cam_h, cam_x, pitch, (0.30, v_hi / H - 0.05, 0.75, 0.99), 0.0) == []


def test_speed_scale_is_stored_per_profile(tmp_path, monkeypatch):
    """模擬器和 GTA 各自記自己學到的車速比例；舊格式 {"scale": x} 當成 GTA 的值（2026-11-21：模擬器讀到 GTA 的 0.966）。"""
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
    """轉向延遲跟 openpilot 的 steerActuatorDelay 一樣是每台「車」的參數：GTA 的追尾鏡頭慢（1.1–1.2 s），
    模擬器快（0.85 s）。模擬器用 GTA 的值 → openpilot 提早轉、R30 彎切進內側車道。"""
    from opbridge.profiles import PROFILES, get

    assert get("gta-vcam").op_env()["OPGTA6_STEER_DELAY_PROFILE"] == "0.80"
    assert get("gta").op_env()["OPGTA6_STEER_DELAY_PROFILE"] == "0.80"
    for name, p in PROFILES.items():
        if p.sim:
            assert float(p.op_env()["OPGTA6_STEER_DELAY_PROFILE"]) < 0.8, name


def test_panorama_sweeps_fill_the_wide_view():
    """120° 全景：一張追尾畫面只蓋到地平線帶 ~40%；鏡頭左右各掃 35° 拼起來 ≥ 95%。畫布只寫真的像素。"""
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
    # 鏡頭往左轉（phi > 0）→ 補到的是全景左半邊多於右半邊
    left_gain = (p.maps(35.0)[2] & ~one)[:, : W // 2].mean()
    right_gain = (p.maps(35.0)[2] & ~one)[:, W // 2:].mean()
    assert left_gain > right_gain
    # 更新只寫有效像素、其餘保留
    src = np.full((1080, 1920, 3), 200, np.uint8)
    canvas = p.update(0.0, src, 0.0)
    assert (canvas[one] == 200).all() and (canvas[~one] == 0).all()
    assert abs(p.fresh_fraction() - one.mean()) < 1e-6
    assert math.isfinite(p.f)


def _run_handoff(ho, t0, t1, *, engaged=True, v=0.0, aeb=True, lane=lambda t: False, can_fire=True, dt=0.05):
    """以 20 Hz 模擬 [t0, t1)，回傳第一次交出的 (時間, 原因) 或 None。"""
    t = t0
    while t < t1:
        r = ho.update(t, engaged, v, aeb, lane(t), can_fire=can_fire)
        if r is not None:
            return t, r
        t += dt
    return None


def test_parked_obstacle_handoff_ignores_lane_flicker():
    """第八十九輪：違停廂型車擋在車道上，openpilot 每隔幾秒看到一下車道 → 舊版 25 s 計時一直歸零、
    AEB 煞了 2 分多鐘。現在：看得到車道（可能在排隊）也只等 60 s。"""
    from opbridge.aeb import ParkedObstacleHandoff

    ho = ParkedObstacleHandoff()
    flicker = lambda t: int(t * 10) % 40 < 3  # 每 4 s 看到車道 0.3 s
    fired = _run_handoff(ho, 1000.0, 1200.0, lane=flicker)
    assert fired is not None
    t, why = fired
    assert why == "in a lane" and 1060.0 <= t <= 1061.0
    assert ho.keep_route(t + 29.0) and not ho.keep_route(t + 31.0)


def test_parked_obstacle_handoff_no_lane_is_faster():
    """完全看不到車道（農場、路外、路口中間被擋住）：25 s 就交給循線。"""
    from opbridge.aeb import ParkedObstacleHandoff

    ho = ParkedObstacleHandoff()
    t, why = _run_handoff(ho, 500.0, 600.0)
    assert why == "no lane in sight" and 525.0 <= t <= 526.0


def test_parked_obstacle_handoff_waits_for_queues_and_flaky_aeb():
    """在車道上排隊（看得到車道）不到 60 s 不交出；AEB 偵測斷斷續續（< 2 s 的空檔）不歸零；
    車子在動、openpilot 沒在開、已經在循線（can_fire=False）都不交出。"""
    from opbridge.aeb import ParkedObstacleHandoff

    assert _run_handoff(ParkedObstacleHandoff(), 0.0, 59.0, lane=lambda t: True) is None
    ho = ParkedObstacleHandoff()
    t = 0.0
    fired = None
    while t < 40.0 and fired is None:  # AEB 每 1.5 s 斷 1 s（第十六輪：頂著拖拉機）
        fired = ho.update(t, True, 0.0, (t % 2.5) < 1.5, False)
        t += 0.05
    assert fired == "no lane in sight" and 25.0 <= t <= 26.5
    assert _run_handoff(ParkedObstacleHandoff(), 0.0, 100.0, v=2.0) is None
    assert _run_handoff(ParkedObstacleHandoff(), 0.0, 100.0, engaged=False) is None
    assert _run_handoff(ParkedObstacleHandoff(), 0.0, 100.0, can_fire=False) is None


def test_near_traffic_counts_other_close_vehicles_only():
    """K 字迴轉前的「旁邊有沒有車」（第九十三輪吊橋：車流裡 K 字迴轉撞上廂型車）：自己的車不算、遠處的車不算。"""
    from types import SimpleNamespace

    from opbridge.egocar import near_traffic

    def d(name, x0, y0, x1, y1, conf=0.8):
        return SimpleNamespace(name=name, conf=conf, xyxy=np.array([x0 * 1920, y0 * 1080, x1 * 1920, y1 * 1080]))

    ego = (0.40, 0.52, 0.60, 0.84)
    me = d("car", 0.40, 0.52, 0.60, 0.84)
    van_beside = d("truck", 0.00, 0.45, 0.25, 0.80)  # 第九十三輪：旁邊車道的廂型車，框寬 0.25
    far_car = d("car", 0.48, 0.40, 0.53, 0.45)  # 遠處的車：又窄又高
    person = d("person", 0.70, 0.40, 0.75, 0.80)
    assert near_traffic([me, far_car, person], 1920, 1080, ego) == 0
    assert near_traffic([me, van_beside, far_car], 1920, 1080, ego) == 1
    assert near_traffic([van_beside], 1920, 1080, None) == 1
    assert near_traffic([d("car", 0.0, 0.45, 0.25, 0.8, conf=0.2)], 1920, 1080, ego) == 0  # 低信心不算
