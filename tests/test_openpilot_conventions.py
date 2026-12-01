"""openpilot conventions (calib: x forward, y right, z down; right-turn curvature positive) -> project conventions (x forward, y left, z up; left turn positive).

Uses the fake backend (opgta6.models.op_testing) to fill model output vectors directly; no model file needed.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from opgta6.models.op_geometry import CameraModel, calib_to_ego, ego_to_calib, project_calib
from opgta6.models.op_testing import FakeSupercomboRunner
from opgta6.models.op_vendor.constants import ModelConstants, Plan
from opgta6.models.op_vendor.modeld_helpers import LONG_SMOOTH_SECONDS
from opgta6.models.openpilot import WARMUP_STEPS, OpenpilotDriver

DT_NS = 50_000_000


def make_driver(**kw) -> tuple[OpenpilotDriver, FakeSupercomboRunner]:
    fake = FakeSupercomboRunner()
    cam = kw.pop("cam", CameraModel.from_hfov(1280, 720, 70.0, height_m=1.22))
    drv = OpenpilotDriver(None, cam, runner=fake, **kw)
    return drv, fake


IMG = np.zeros((720, 1280, 3), np.uint8)


def run_steps(drv: OpenpilotDriver, n: int, v_ego: float | None = 10.0, start: int = 0):
    res = None
    for i in range(start, start + n):
        res = drv.step(IMG, v_ego=v_ego, t_ns=(i + 1) * DT_NS)
    return res


def test_curvature_sign_right_turn_becomes_negative() -> None:
    """openpilot action[0] > 0 = rightward lateral acceleration -> desiredCurvature > 0 (right) -> project curvature < 0."""
    drv, fake = make_driver()
    fake.raw("action")[:2] = [2.0, 0.5]  # lateral acceleration 2 m/s² (right), longitudinal 0.5 m/s²
    res = run_steps(drv, WARMUP_STEPS + 1, v_ego=10.0)
    assert res.valid
    assert res.desired_lat_accel == pytest.approx(-2.0)
    assert res.desired_curvature == pytest.approx(-2.0 / 10.0**2)
    assert res.desired_curvature_raw == pytest.approx(-0.02)

    fake.raw("action")[0] = -1.5  # to the left
    res = run_steps(drv, 1, v_ego=10.0, start=WARMUP_STEPS + 1)
    assert res.desired_curvature == pytest.approx(1.5 / 100.0) and res.desired_curvature > 0


def test_curvature_uses_min_speed_2p5() -> None:
    """get_action_from_model：curvature = action[0] / max(2.5, v)²。"""
    drv, fake = make_driver()
    fake.raw("action")[0] = -1.0
    res = run_steps(drv, WARMUP_STEPS + 1, v_ego=1.0)
    assert res.desired_curvature == pytest.approx(1.0 / 2.5**2)


def test_low_speed_holds_previous_curvature() -> None:
    drv, fake = make_driver()
    fake.raw("action")[0] = 2.0
    run_steps(drv, WARMUP_STEPS + 2, v_ego=10.0)
    fake.raw("action")[0] = -3.0
    res = run_steps(drv, 1, v_ego=0.1, start=WARMUP_STEPS + 2)  # < MIN_LAT_CONTROL_SPEED (0.3)
    assert res.desired_curvature == pytest.approx(-0.02)  # holds the previous value
    assert res.desired_curvature_raw == pytest.approx(3.0 / 2.5**2)


def test_should_stop_and_accel_smoothing() -> None:
    drv, fake = make_driver()
    fake.raw("action")[1] = 0.0
    res = run_steps(drv, WARMUP_STEPS + 1, v_ego=0.1)
    assert res.should_stop  # v < 0.3 and a < 0.1
    res = run_steps(drv, 1, v_ego=5.0, start=WARMUP_STEPS + 1)
    assert not res.should_stop

    drv, fake = make_driver()
    fake.raw("action")[1] = 1.0
    alpha = 1 - math.exp(-ModelConstants.MODEL_RUN_FREQ ** -1 / LONG_SMOOTH_SECONDS)
    vals = [run_steps(drv, 1, v_ego=10.0, start=i).desired_accel for i in range(WARMUP_STEPS + 3)]
    # no smoothing during warm-up; afterwards a_k = 1 - (1 - alpha)^k
    expect = [1 - (1 - alpha) ** k for k in (1, 2, 3)]
    np.testing.assert_allclose(vals[WARMUP_STEPS:], expect, rtol=1e-5)
    assert res.desired_accel_raw == pytest.approx(0.0)


def test_plan_conversion() -> None:
    drv, fake = make_driver()
    plan = fake.mu("plan")
    plan[:, Plan.POSITION] = np.stack([np.linspace(0, 100, 33), np.linspace(0, 3, 33), np.full(33, 0.4)], 1)
    plan[:, Plan.VELOCITY] = [20.0, 1.0, -0.2]
    plan[:, Plan.ACCELERATION] = [0.5, 0.3, 0.0]
    plan[:, Plan.T_FROM_CURRENT_EULER] = [0.0, 0.01, 0.1]
    plan[:, Plan.ORIENTATION_RATE] = [0.0, 0.0, 0.2]
    res = run_steps(drv, 1)
    np.testing.assert_allclose(res.plan_xyz[:, 0], np.linspace(0, 100, 33), rtol=1e-6)
    np.testing.assert_allclose(res.plan_xyz[:, 1], -np.linspace(0, 3, 33), rtol=1e-6)  # right -> left positive
    np.testing.assert_allclose(res.plan_xyz[:, 2], -0.4, rtol=1e-6)  # camera 0.4 down -> road point z = -0.4
    np.testing.assert_allclose(res.plan_v[0], [20.0, -1.0, 0.2], rtol=1e-6)
    np.testing.assert_allclose(res.plan_a[0], [0.5, -0.3, 0.0], rtol=1e-6, atol=1e-9)
    assert res.plan_yaw[0] == pytest.approx(-0.1)
    assert res.plan_yaw_rate[0] == pytest.approx(-0.2)
    np.testing.assert_allclose(res.plan_t, ModelConstants.T_IDXS, rtol=1e-6)


def test_lane_lines_and_edges_conversion() -> None:
    drv, fake = make_driver(cam=CameraModel.from_hfov(1280, 720, 70.0, height_m=1.3))
    ll = fake.mu("lane_lines")
    ll[:, :, 0] = np.array([-5.4, -1.8, 1.8, 5.4])[:, None]  # calib y (right positive): 0 is leftmost
    ll[:, :, 1] = 1.3  # road surface 1.3 m below the camera
    fake.raw("lane_lines_prob")[:] = [-9, 9, -9, 9, -9, 9, -9, -9]  # sigmoid → [1::2]
    re = fake.mu("road_edges")
    re[0, :, 0], re[1, :, 0] = -7.0, 6.0
    re[:, :, 1] = 1.3
    res = run_steps(drv, 1)
    assert res.lane_lines.shape == (4, 33, 2) and res.road_edges.shape == (2, 33, 2)
    np.testing.assert_allclose(res.lane_lines[:, 0, 1], [5.4, 1.8, -1.8, -5.4], rtol=1e-6)  # left positive; index 0 is still leftmost
    np.testing.assert_allclose(res.lane_lines[0, :, 0], ModelConstants.X_IDXS, rtol=1e-6)
    np.testing.assert_allclose(res.lane_lines_z, 0.0, atol=1e-6)
    np.testing.assert_allclose(res.road_edges[:, 0, 1], [7.0, -6.0], rtol=1e-6)
    np.testing.assert_allclose(res.lane_line_probs, [1, 1, 1, 0], atol=1e-3)
    assert res.lane_center_y == pytest.approx(0.0, abs=1e-6)


def test_pose_lead_and_height_conversion() -> None:
    drv, fake = make_driver()
    fake.mu("pose")[:] = [12.0, 0.5, 0.1, 0.01, 0.02, 0.3]  # trans (x forward, y right, z down), rot (roll, pitch, yaw; z down)
    fake.mu("road_transform")[:] = [0.0, 0.0, 1.31, 0.0, 0.0, 0.0]
    fake.mu("lead")[0, :, :] = [40.0, 1.0, 15.0, -0.5]  # x, y (right), v, a
    fake.raw("lead_prob")[:] = [9.0, -9.0, -9.0]
    res = run_steps(drv, 1, v_ego=None)
    np.testing.assert_allclose(res.pose_v, [12.0, -0.5, -0.1], rtol=1e-6)
    np.testing.assert_allclose(res.pose_w, [0.01, -0.02, -0.3], rtol=1e-6)  # yaw rate left positive
    assert res.model_height_m == pytest.approx(1.31, rel=1e-5)
    assert res.v_ego == pytest.approx(12.0) and res.v_ego_source == "pose"
    lead = res.leads[0]
    assert lead.x[0] == pytest.approx(40.0) and lead.y[0] == pytest.approx(-1.0) and lead.v[0] == pytest.approx(15.0)
    assert res.lead is lead and res.leads[1].prob < 0.01


def test_v_ego_source_plan() -> None:
    drv, fake = make_driver(v_ego_source="plan")
    fake.mu("pose")[0] = 30.0
    fake.mu("plan")[0, Plan.VELOCITY] = [8.0, 0.0, 0.0]
    res = run_steps(drv, 1, v_ego=None)
    assert res.v_ego == pytest.approx(8.0) and res.v_ego_source == "plan"
    res = run_steps(drv, 1, v_ego=3.0, start=1)
    assert res.v_ego == pytest.approx(3.0) and res.v_ego_source == "given"


def test_yaw_rate_and_curvature_signs_agree() -> None:
    """Model turns left (openpilot lateral acceleration < 0, yaw rate z < 0) -> project curvature > 0, yaw rate > 0, path bends toward +y."""
    drv, fake = make_driver()
    fake.raw("action")[0] = -1.0
    fake.mu("pose")[:] = [10.0, 0, 0, 0, 0, -0.1]
    xs = np.linspace(0, 60, 33)
    fake.mu("plan")[:, Plan.POSITION] = np.stack([xs, -0.005 * xs**2, np.zeros(33)], 1)  # to the left (negative in y-right)
    res = run_steps(drv, WARMUP_STEPS + 1, v_ego=None)
    assert res.desired_curvature > 0 and res.pose_w[2] > 0 and res.plan_xyz[-1, 1] > 0


def test_projection_left_is_left_and_round_trip() -> None:
    cam = CameraModel.from_hfov(1280, 720, 70.0, height_m=1.22)
    drv, fake = make_driver(cam=cam)
    uv = drv.project_to_image(np.array([[20.0, 0.0, 0.0], [20.0, 2.0, 0.0], [20.0, -2.0, 0.0], [-5.0, 0.0, 0.0]]))
    assert uv[0, 0] == pytest.approx(cam.cx, abs=1e-6)  # straight ahead is at the frame center
    assert uv[1, 0] < cam.cx < uv[2, 0]  # y left positive -> left side of the frame
    assert uv[0, 1] > cam.cy  # road surface below the horizon
    assert np.isnan(uv[3]).all()  # behind the camera
    pts = np.array([[15.0, 1.0, 0.2], [50.0, -3.0, -0.4]])
    np.testing.assert_allclose(ego_to_calib(calib_to_ego(pts, 1.22), 1.22), pts)
    np.testing.assert_allclose(drv.project_to_image(pts), project_calib(cam, ego_to_calib(pts, 1.22)))
    # different output resolution: proportional
    np.testing.assert_allclose(drv.project_to_image(pts, 640, 360), drv.project_to_image(pts) / 2, rtol=1e-9)


def test_camera_helpers() -> None:
    cam = CameraModel.from_hfov(1920, 1080, 90.0)
    assert cam.fx == pytest.approx(960.0) and cam.hfov_deg == pytest.approx(90.0)
    assert cam.scaled(1280, 720).hfov_deg == pytest.approx(90.0)
    up = cam.replace(pitch_deg=5.0)  # camera pitched down -> vanishing point above center
    assert up.vanishing_point()[1] < cam.cy
    left = cam.replace(yaw_deg=3.0)  # camera turned left -> vanishing point right of center
    assert left.vanishing_point()[0] > cam.cx
    est = cam.with_vanishing_point(*cam.replace(pitch_deg=2.0, yaw_deg=-1.5).vanishing_point())
    assert est.pitch_deg == pytest.approx(2.0, abs=1e-6) and est.yaw_deg == pytest.approx(-1.5, abs=1e-6)
    assert CameraModel.from_dict(cam.to_dict()) == cam
    assert CameraModel.comma_os04c10().fx == pytest.approx(1141.5)
    assert CameraModel.gta_chase().pitch_deg == 8.0


def test_to_plan() -> None:
    drv, fake = make_driver()
    fake.raw("action")[:2] = [-1.0, -0.5]
    fake.mu("pose")[0] = 10.0
    res = run_steps(drv, WARMUP_STEPS + 1, v_ego=None)
    plan = res.to_plan()
    assert plan.valid and plan.curvature == pytest.approx(res.desired_curvature)
    assert plan.path_xy.shape == (33, 2) and plan.v_est == pytest.approx(10.0)
    assert plan.sources == ["openpilot"]


def test_make_camera_and_confidence_mapping() -> None:
    from opgta6.models.openpilot import confidence_from_score, make_camera

    cam = make_camera(width=1920, height=1080, hfov_deg=70.0, height_m=1.4, pitch_deg=3.0)
    assert cam.hfov_deg == pytest.approx(70.0) and cam.height_m == 1.4 and cam.pitch_deg == 3.0
    assert confidence_from_score(0.0) == 1.0
    assert confidence_from_score(ModelConstants.RYG_GREEN) == pytest.approx(0.7)
    assert confidence_from_score(ModelConstants.RYG_YELLOW) == pytest.approx(0.3)
    assert confidence_from_score(1.0) == 0.0 and confidence_from_score(float("nan")) == 0.0
    s = np.linspace(0, 0.3, 50)
    assert np.all(np.diff([confidence_from_score(x) for x in s]) <= 0)  # monotonic


def test_confidence_fields_types() -> None:
    drv, fake = make_driver()
    res = run_steps(drv, 1)
    assert res.warming_up and res.confidence == 0.0 and res.confidence_class == "red"
    res = run_steps(drv, WARMUP_STEPS, start=1)
    assert isinstance(res.confidence, float) and 0.0 <= res.confidence <= 1.0
    assert res.confidence_class in ("green", "yellow", "red")
    np.testing.assert_array_equal(res.plan_xy, res.plan_xyz[:, :2])
