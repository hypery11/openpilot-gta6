"""光流測速：用相機模型把有紋理的平地照已知速度、偏航率移動 → 找回車速與偏航率。"""

import math

import cv2
import numpy as np
import pytest

from opgta6.protocol import FMT_BGR24, FMT_NV12
from opgta6.types import Frame, bgr_to_nv12
from opgta6.vision.camera_model import CameraModel, EgoCarBox, ego_car_polygons
from opgta6.vision.flow import FlowConfig, FlowSpeedEstimator

FPS = 30.0
RES = 0.05  # 紋理 m/px
T = 2048


@pytest.fixture(scope="module")
def scene():
    cam = CameraModel.sim_chase(1280, 720)
    gx, gy, ok = cam.ground_maps()
    rng = np.random.default_rng(1)
    tex = cv2.GaussianBlur(rng.normal(0, 1, (T, T)).astype(np.float32), (0, 0), 3) * 6
    tex += cv2.GaussianBlur(rng.normal(0, 1, (T, T)).astype(np.float32), (0, 0), 25) * 25
    tex = np.clip(110 + tex * 12, 0, 255).astype(np.float32)
    cars = [np.round(p).astype(np.int32) for p in ego_car_polygons(cam, EgoCarBox(margin_m=0.0))]

    def render(X0: float, Y0: float, psi: float) -> np.ndarray:
        c, s = math.cos(psi), math.sin(psi)
        xw = X0 + gx * c - gy * s
        yw = Y0 + gx * s + gy * c
        img = cv2.remap(tex, (xw / RES) % T, (yw / RES) % T, cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)
        img[~ok] = 170
        bgr = cv2.cvtColor(img.astype(np.uint8), cv2.COLOR_GRAY2BGR)
        for p in cars:
            cv2.fillPoly(bgr, [p], (30, 30, 160))  # 自車（不動）
        return bgr

    return cam, render


def drive(render, v: float, yaw_dps: float, n: int = 10):
    """等速、等偏航率行駛 n 張影格；回傳 [(影像, t_ns)]。"""
    out = []
    x = y = psi = 0.0
    dt = 1.0 / FPS
    w = math.radians(yaw_dps)
    for i in range(n):
        out.append((render(x, y, psi), int(round(i * dt * 1e9))))
        pm = psi + 0.5 * w * dt
        x += v * dt * math.cos(pm)
        y += v * dt * math.sin(pm)
        psi += w * dt
    return out


def run(est: FlowSpeedEstimator, frames):
    vs, ws, res = [], [], []
    for img, t in frames:
        r = est.process(img, t_ns=t)
        res.append(r)
        if r.valid and not r.duplicate:
            vs.append(r.v_mps)
            ws.append(math.degrees(r.yaw_rate_rps))
    return np.array(vs), np.array(ws), res


@pytest.mark.parametrize("v", [5.0, 15.0, 30.0])
def test_speed_straight(scene, v):
    cam, render = scene
    vs, ws, res = run(FlowSpeedEstimator(cam=cam), drive(render, v, 0.0))
    assert len(vs) >= 8
    assert np.median(vs) == pytest.approx(v, rel=0.06)
    assert abs(np.median(ws)) < 1.0
    assert all(r.n_points > 100 for r in res[1:])


@pytest.mark.parametrize("v,yaw", [(12.0, 15.0), (12.0, -20.0), (20.0, 8.0)])
def test_speed_and_yaw_rate_in_turn(scene, v, yaw):
    cam, render = scene
    vs, ws, _ = run(FlowSpeedEstimator(cam=cam), drive(render, v, yaw))
    assert np.median(vs) == pytest.approx(v, rel=0.06)
    assert np.median(ws) == pytest.approx(yaw, abs=1.5)  # 地平線帶的水平光流
    assert np.sign(np.median(ws)) == np.sign(yaw)  # 左轉為正


def test_duplicate_frames_do_not_fake_zero_speed(scene):
    """60 fps 串流裡的 30 fps 遊戲：每張影格重複一次。重複影格不能把速度算成 0，dt 也要跨過重複。"""
    cam, render = scene
    frames = drive(render, 15.0, 0.0, n=8)
    seq = []
    for img, t in frames:
        seq.append((img, t))
        seq.append((img.copy(), t + int(1e9 / 60)))  # 半格後收到同一張畫面
    est = FlowSpeedEstimator(cam=cam)
    vs, _, res = run(est, seq)
    dups = [r for r in res if r.duplicate]
    assert len(dups) >= 7
    assert np.median(vs) == pytest.approx(15.0, rel=0.06)
    fresh = [r for r in res if r.valid and not r.duplicate]
    assert all(r.dt_s == pytest.approx(1 / FPS, abs=2e-3) for r in fresh)
    assert all(d.v_mps is None or d.v_mps > 10 for d in dups)  # 重複影格沿用上一個估計


def test_a_picture_that_stops_changing_means_the_car_stopped(scene):
    """撞上東西瞬間停住：之後每張都一樣。短暫的重複照舊沿用上一個估計，超過 static_after_s 就是 0。"""
    cam, render = scene
    frames = drive(render, 9.0, 0.0, n=8)
    last_img, t_last = frames[-1]
    dt = int(1e9 / FPS)
    seq = frames + [(last_img.copy(), t_last + k * dt) for k in range(1, 31)]  # 停住 1 s
    est = FlowSpeedEstimator(cam=cam)
    _, _, res = run(est, seq)
    tail = res[len(frames):]
    early = [r for k, r in enumerate(tail, 1) if k * dt / 1e9 < 0.45]
    late = [r for k, r in enumerate(tail, 1) if k * dt / 1e9 > 0.55]
    assert early and all(r.valid and r.v_mps > 5.0 for r in early)
    assert late and all(r.valid and r.v_mps == 0.0 and r.reason == "static" for r in late)
    # 又動起來：照常量測（中間隔太久 → 先重設參考影格）
    more = drive(render, 9.0, 0.0, n=6)
    t0 = seq[-1][1] + dt
    _, _, res2 = run(est, [(img, t0 + t) for img, t in more])
    assert any(r.valid and not r.duplicate and r.v_mps > 5.0 for r in res2)


def test_accepts_frames_bgr_and_nv12(scene):
    cam, render = scene
    for fmt in (FMT_BGR24, FMT_NV12):
        est = FlowSpeedEstimator(cam=cam)
        vs = []
        for i, (img, t) in enumerate(drive(render, 10.0, 0.0, n=6)):
            data = img if fmt == FMT_BGR24 else bgr_to_nv12(img)
            r = est.process(Frame(i, t, 1280, 720, fmt, data))
            if r.valid:
                vs.append(r.v_mps)
        assert np.median(vs) == pytest.approx(10.0, rel=0.08), fmt


def test_speed_scale_calibration(scene):
    cam, render = scene
    vs, _, _ = run(FlowSpeedEstimator(cam=cam, cfg=FlowConfig(speed_scale=0.5)), drive(render, 10.0, 0.0, n=6))
    assert np.median(vs) == pytest.approx(5.0, rel=0.08)


def test_textureless_is_invalid():
    est = FlowSpeedEstimator()
    flat = np.full((720, 1280, 3), 100, np.uint8)
    est.process(flat, t_ns=0)
    noise = flat.copy()
    noise[::7, ::7] = 101  # 幾乎沒紋理但不完全相同（不是重複影格）
    r = est.process(noise, t_ns=33_333_333)
    assert not r.valid and r.reason in ("too_few_points", "duplicate")


def test_budget_320x180(scene):
    """每張影格 ≤ 5 ms 的預算（約 320×180，含縮圖與光流）。測試只擋明顯退化，實際量測寫在報告。"""
    cam, render = scene
    est = FlowSpeedEstimator(cam=cam)
    _, _, res = run(est, drive(render, 15.0, 5.0, n=12))
    assert est.work_wh == (320, 180)
    ms = [r.ms for r in res[1:]]
    assert np.median(ms) < 12.0
