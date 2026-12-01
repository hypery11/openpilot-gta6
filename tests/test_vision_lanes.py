"""Lane lines: project known lane lines into the image through the camera model -> recover lateral offset, heading and curvature."""

import math
import time

import cv2
import numpy as np
import pytest

from opgta6.vision.camera_model import CameraModel, EgoCarBox, ego_car_polygons
from opgta6.vision.lanes import LaneConfig, LaneDetector


def render_road(
    cam: CameraModel,
    offset: float,
    heading: float,
    curvature: float,
    lane_w: float = 3.5,
    phase: float = 0.0,
    draw_car: bool = True,
    lines: bool = True,
    seed: int = 0,
) -> np.ndarray:
    """Simulator-style road: dashed white line left of the ego lane (3 m / 9 m), solid white line on the right, double yellow further left, sidewalk beyond the right shoulder.

    Lane center (relative to the ego car, left positive): y_c(x) = offset + tan(heading)·x + ½·curvature·x².
    """
    gx, gy, ok = cam.ground_maps()
    rng = np.random.default_rng(seed)
    x = gx.astype(np.float64)
    dy = gy.astype(np.float64) - (offset + math.tan(heading) * x + 0.5 * curvature * x * x)
    img = np.empty((cam.height, cam.width, 3), np.float32)
    img[:] = (88, 88, 88)
    img += rng.normal(0, 6, (cam.height, cam.width))[..., None].astype(np.float32)
    hw, lw = lane_w / 2, 0.15

    def paint(m, col):
        img[m & ok] = col

    if lines:
        dash = np.mod(x + phase, 12.0) < 3.0
        paint((np.abs(dy - hw) < lw / 2) & dash, (235, 235, 235))
        paint(np.abs(dy + hw) < lw / 2, (235, 235, 235))
        paint(np.abs(dy - (hw + lane_w) - 0.15) < lw / 2, (30, 200, 230))
        paint(np.abs(dy - (hw + lane_w) + 0.15) < lw / 2, (30, 200, 230))
    paint(dy < -(hw + 0.5), (150, 150, 145))
    img[~ok] = (200, 170, 140)
    out = np.clip(img, 0, 255).astype(np.uint8)
    if draw_car:
        for poly in ego_car_polygons(cam, EgoCarBox(margin_m=0.0)):
            cv2.fillPoly(out, [np.round(poly).astype(np.int32)], (40, 30, 150))
    return out


CASES = [
    (0.0, 0.0, 0.0),
    (0.5, 0.0, 0.0),
    (-0.6, 2.0, 0.0),
    (0.3, -3.0, 0.004),
    (0.0, 0.0, -0.006),
    (1.2, 1.0, 0.002),
    (-1.0, -1.5, -0.003),
]


@pytest.mark.parametrize("offset,heading_deg,curv", CASES)
def test_recovers_offset_heading_curvature(offset, heading_deg, curv):
    cam = CameraModel.sim_chase(1280, 720)
    det = LaneDetector(cam=cam)
    r = det.process(render_road(cam, offset, math.radians(heading_deg), curv))
    assert r.valid, r.reason
    assert r.lateral_offset_m == pytest.approx(offset, abs=0.15)
    assert math.degrees(r.heading_rad) == pytest.approx(heading_deg, abs=0.5)
    assert r.curvature == pytest.approx(curv, abs=1.0e-3)
    assert r.lane_width_m == pytest.approx(3.5, abs=0.25)
    assert r.confidence > 0.3
    assert r.left is not None and r.right is not None


def test_sign_convention_matches_control_layer():
    """Lane center left of the ego car -> positive offset; lane_to_path's y(x) = off + tan(h)·x + ½κx² must pass through the true center line."""
    from opgta6.control.lateral import lane_to_path

    cam = CameraModel.sim_chase()
    off, h, k = 0.8, math.radians(2.0), 0.003
    r = LaneDetector(cam=cam).process(render_road(cam, off, h, k))
    assert r.lateral_offset_m > 0
    path = lane_to_path(r.lateral_offset_m, r.heading_rad, r.curvature, length_m=40.0, n=9)
    truth = off + math.tan(h) * path[:, 0] + 0.5 * k * path[:, 0] ** 2
    np.testing.assert_allclose(path[:, 1], truth, atol=0.25)


@pytest.mark.parametrize("wh", [(1920, 1080), (960, 540)])
def test_other_resolutions(wh):
    cam = CameraModel.sim_chase(*wh)
    r = LaneDetector(cam=cam).process(render_road(cam, -0.4, math.radians(1.5), 0.002))
    assert r.valid
    assert r.lateral_offset_m == pytest.approx(-0.4, abs=0.15)
    assert math.degrees(r.heading_rad) == pytest.approx(1.5, abs=0.5)


def test_hood_camera_without_ego_mask():
    cam = CameraModel.sim_hood(1280, 720)
    det = LaneDetector(cam=cam, car=EgoCarBox(enabled=False), cfg=LaneConfig(x_range_m=(4.0, 60.0)))
    r = det.process(render_road(cam, 0.4, math.radians(-1.0), 0.0, draw_car=False))
    assert r.valid, r.reason
    assert r.lateral_offset_m == pytest.approx(0.4, abs=0.15)
    assert math.degrees(r.heading_rad) == pytest.approx(-1.0, abs=0.5)


def test_no_lines_is_invalid():
    cam = CameraModel.sim_chase()
    det = LaneDetector(cam=cam)
    r = det.process(render_road(cam, 0.0, 0.0, 0.0, lines=False))
    assert not r.valid and r.lateral_offset_m is None


def test_tracking_over_sequence_with_moving_dashes():
    """Dashes move with the car (phase changes); tracking mode must stay stable."""
    cam = CameraModel.sim_chase()
    det = LaneDetector(cam=cam)
    offs = []
    for i in range(12):
        r = det.process(render_road(cam, 0.3, math.radians(0.5), 0.001, phase=i * 0.5, seed=i))
        assert r.valid
        offs.append(r.lateral_offset_m)
    assert np.ptp(offs) < 0.15 and abs(np.mean(offs) - 0.3) < 0.12


def test_ego_car_region_is_masked():
    """An ego car painted white (white car) must not be taken for a lane line."""
    cam = CameraModel.sim_chase()
    img = render_road(cam, 0.0, 0.0, 0.0, draw_car=False)
    for poly in ego_car_polygons(cam, EgoCarBox(margin_m=0.0)):
        cv2.fillPoly(img, [np.round(poly).astype(np.int32)], (240, 240, 240))
        cv2.polylines(img, [np.round(poly).astype(np.int32)], True, (40, 40, 40), 3)
    r = LaneDetector(cam=cam).process(img)
    assert r.valid and abs(r.lateral_offset_m) < 0.15


def test_draw_and_timing():
    cam = CameraModel.sim_chase()
    det = LaneDetector(cam=cam)
    img = render_road(cam, 0.2, 0.0, 0.0)
    r = det.process(img)
    out = det.draw(img.copy(), r)
    assert not np.array_equal(out, img)
    ts = []
    for _ in range(20):
        t0 = time.perf_counter()
        det.process(img)
        ts.append(time.perf_counter() - t0)
    assert np.median(ts) < 0.015  # measured about 1 ms (M4 Pro)
