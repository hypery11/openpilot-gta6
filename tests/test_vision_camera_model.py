"""CameraModel: intrinsics and extrinsics, image <-> ground projection, bird's-eye grid, ego-car mask."""

import math

import numpy as np
import pytest

from opgta6.vision.camera_model import (
    CameraModel,
    EgoCarBox,
    ego_car_polygon,
    ego_car_polygons,
    exclusion_mask,
    rect_norm_to_px,
)


def test_intrinsics_from_hfov():
    cam = CameraModel(width=1280, height=720, hfov_deg=70.0)
    assert cam.fx == pytest.approx(640.0 / math.tan(math.radians(35.0)))
    assert cam.fy == cam.fx
    assert cam.principal == (640.0, 360.0)
    # a distant point straight ahead at horizontal level lands on the horizon
    v_h = cam.horizon_v()
    uv, ok = cam.project(np.array([[1e5, 0.0, cam.cam_height_m]]))
    assert ok[0] and uv[0, 1] == pytest.approx(v_h, abs=0.01) and uv[0, 0] == pytest.approx(640.0, abs=0.01)
    assert v_h < 360.0  # camera pitched down -> horizon above the image center


@pytest.mark.parametrize("cam", [CameraModel.sim_chase(), CameraModel.sim_hood(1920, 1080), CameraModel(yaw_deg=7.0, pitch_deg=3.0)])
def test_ground_roundtrip(cam):
    xy = np.array([[5.0, 0.0], [12.0, 2.5], [30.0, -4.0], [60.0, 1.0]])
    uv, ok = cam.ground_to_image(xy)
    back, ok2 = cam.image_to_ground(uv)
    m = ok & ok2
    assert m.sum() >= 3
    np.testing.assert_allclose(back[m], xy[m], atol=1e-6)
    # homography agrees with point-by-point projection
    H = cam.H_ground_to_image()
    q = (H @ np.concatenate([xy, np.ones((len(xy), 1))], axis=1).T).T
    np.testing.assert_allclose(q[m, :2] / q[m, 2:], uv[m], atol=1e-6)


def test_conventions_left_is_left():
    cam = CameraModel.sim_chase()
    uv, _ = cam.ground_to_image(np.array([[20.0, 2.0], [20.0, -2.0], [10.0, 0.0], [40.0, 0.0]]))
    assert uv[0, 0] < 640 < uv[1, 0]  # y left positive -> left side of the image
    assert uv[2, 1] > uv[3, 1]  # nearer points are lower in the image
    _, ok = cam.image_to_ground(np.array([[640.0, 100.0]]))  # above the horizon
    assert not ok[0]


def test_scaled_keeps_rays():
    cam = CameraModel.sim_chase(1920, 1080)
    small = cam.scaled(320, 180)
    xy = np.array([[25.0, 1.5]])
    uv_big, _ = cam.ground_to_image(xy)
    uv_small, _ = small.ground_to_image(xy)
    np.testing.assert_allclose(uv_small * 6.0, uv_big, atol=1e-6)


def test_pitch_from_horizon_inverse():
    cam = CameraModel(width=1280, height=720, hfov_deg=70.0, pitch_deg=8.0)
    p = CameraModel.pitch_from_horizon(cam.horizon_v(), 720, 70.0, 1280)
    assert p == pytest.approx(8.0, abs=1e-9)


def test_bev_grid_maps_to_image():
    cam = CameraModel.sim_chase()
    bev = cam.bev((-2.0, 60.0), (-8.0, 8.0), 0.25, 0.05)
    assert bev.shape == (248, 320)
    r, c = bev.row_of_x(30.0), bev.col_of_y(-1.75)
    q = bev.H_bev_to_image @ np.array([c, r, 1.0])
    uv, _ = cam.ground_to_image(np.array([[30.0, -1.75]]))
    np.testing.assert_allclose(q[:2] / q[2], uv[0], atol=1e-6)
    assert bev.x_of_row(r) == pytest.approx(30.0) and bev.y_of_col(c) == pytest.approx(-1.75)


def test_ego_car_mask_chase_cam():
    cam = CameraModel.sim_chase()
    polys = ego_car_polygons(cam, EgoCarBox(margin_m=0.0))
    assert len(polys) == 2
    hull = ego_car_polygon(cam, EgoCarBox(margin_m=0.0))
    x0, y0 = hull[:, 0].min() / 1280, hull[:, 1].min() / 720
    x1 = hull[:, 0].max() / 1280
    # chase camera: the ego car is at the bottom center of the frame, roof at about 45% of the frame height
    assert 0.25 < x0 < 0.4 and 0.6 < x1 < 0.75
    assert 0.4 < y0 < 0.5
    m = exclusion_mask(cam, EgoCarBox(), [(0.015, 0.73, 0.175, 0.97)])
    assert m[700, 640] == 0  # ego car
    assert m[650, 100] == 0  # minimap
    assert m[300, 640] == 255  # road ahead
    # hood camera: ego-car mask turned off
    assert ego_car_polygons(CameraModel.sim_hood(), EgoCarBox(enabled=False)) == []
    assert (exclusion_mask(CameraModel.sim_hood(), EgoCarBox(enabled=False)) == 255).all()


def test_rect_norm_to_px_clamps():
    assert rect_norm_to_px((0.015, 0.73, 0.175, 0.97), 1280, 720) == (19, 526, 224, 698)
    assert rect_norm_to_px((-0.1, -0.1, 2.0, 2.0), 100, 50) == (0, 0, 100, 50)


def test_dict_roundtrip():
    cam = CameraModel(width=1920, height=1080, hfov_deg=65.0, cam_height_m=2.0, pitch_deg=6.0, x_m=-5.0, yaw_deg=1.0)
    assert CameraModel.from_dict(cam.to_dict()) == cam
