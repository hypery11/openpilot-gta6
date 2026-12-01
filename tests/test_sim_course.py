"""Simulator track: continuous geometry, closed loop, radius range, left/right bends and S-bends, no self-intersection, coordinate projection, lane layout."""

import math

import numpy as np
import pytest

from opgta6.sim.course import Course, RoadLayout, wrap_angle
from opgta6.sim.world import SimWorld, WorldConfig


@pytest.fixture(scope="module")
def course() -> Course:
    return Course.default()


def test_segments_join_continuously(course):
    segs = course.segments
    for i, seg in enumerate(segs):
        nxt = segs[(i + 1) % len(segs)]
        x, y, psi = seg.pose(seg.length)
        assert math.hypot(x - nxt.x0, y - nxt.y0) < 1e-6, f"segment {i}: end position is not continuous"
        assert abs(wrap_angle(psi - nxt.psi0)) < 1e-9, f"segment {i}: end heading is not continuous"
        if i + 1 < len(segs):
            assert nxt.s0 == pytest.approx(seg.s1)
    assert course.length == pytest.approx(segs[-1].s1)


def test_dense_sampling_is_continuous(course):
    s = np.arange(0.0, course.length, 0.25)
    pts = np.array([course.pose(si) for si in s])
    step = np.hypot(np.diff(pts[:, 0]), np.diff(pts[:, 1]))
    # chord <= arc length, and with 0.25 m arcs at R >= 30 m the chord error is tiny -> no jumps
    assert step.max() <= 0.25 + 1e-9
    assert step.min() >= 0.25 * (1 - 1e-4)
    dpsi = np.abs([wrap_angle(a) for a in np.diff(pts[:, 2])])
    assert dpsi.max() <= 0.25 / 30.0 + 1e-9  # heading rate <= 1/R_min
    # one lap returns to the start
    x_end, y_end, psi_end = course.segments[-1].pose(course.segments[-1].length)
    assert math.hypot(x_end - pts[0, 0], y_end - pts[0, 1]) < 1e-6
    assert abs(wrap_angle(psi_end - pts[0, 2])) < 1e-9
    # total turning angle = +360°
    total = sum(seg.curvature * seg.length for seg in course.segments)
    assert total == pytest.approx(2 * math.pi, abs=1e-9)


def test_course_shape_requirements(course):
    assert 3000.0 <= course.length <= 8000.0  # a few km
    arcs = [seg for seg in course.segments if seg.is_arc]
    radii = [1.0 / abs(seg.curvature) for seg in arcs]
    assert min(radii) == pytest.approx(30.0) and max(radii) == pytest.approx(300.0)
    assert all(30.0 - 1e-9 <= r <= 300.0 + 1e-9 for r in radii)
    assert any(seg.curvature > 0 for seg in arcs) and any(seg.curvature < 0 for seg in arcs)
    # S-bend: adjacent opposite-direction arcs (at most one straight of <= 150 m between them)
    segs = course.segments
    s_bends = 0
    for i, seg in enumerate(segs):
        if not seg.is_arc:
            continue
        j = (i + 1) % len(segs)
        if not segs[j].is_arc and segs[j].length <= 150.0:
            j = (j + 1) % len(segs)
        if segs[j].is_arc and segs[j].curvature * seg.curvature < 0:
            s_bends += 1
    assert s_bends >= 3


def test_no_self_overlap(course):
    cs = course.samples(4.0)
    P = np.stack([cs.x, cs.y], axis=1)
    n = len(P)
    D = np.sqrt(((P[:, None, :] - P[None, :, :]) ** 2).sum(-1))
    idx = np.arange(n)
    sep = np.abs(idx[:, None] - idx[None, :])
    sep = np.minimum(sep, n - sep) * (course.length / n)
    far_apart = sep > 120.0
    clearance = 2 * course.layout.sidewalk_outer + 10.0
    assert D[far_apart].min() > clearance


@pytest.mark.parametrize("seed", range(5))
def test_projection_round_trip(course, seed):
    rng = np.random.default_rng(seed)
    for _ in range(200):
        s = rng.uniform(0, course.length)
        d = rng.uniform(-9.0, 9.0)
        x, y, _ = course.pose(s, d)
        s2, d2 = course.project(x, y, s_hint=s + rng.uniform(-20, 20))
        ds = (s2 - s + course.length / 2) % course.length - course.length / 2
        assert abs(ds) < 1e-6 and d2 == pytest.approx(d, abs=1e-6)
        s3, d3 = course.project(x, y)  # global search
        assert abs((s3 - s + course.length / 2) % course.length - course.length / 2) < 1e-6
        assert d3 == pytest.approx(d, abs=1e-6)


def test_lane_layout():
    lay = RoadLayout()
    assert lay.half_width == 7.0 and lay.lane_width == 3.5
    assert lay.right_lane_center == -5.25
    assert lay.lane_center(1, 1) == -1.75
    assert lay.lane_center(0, -1) == 5.25
    assert lay.travel_center == -3.5
    assert sorted(lay.dashed_white_offsets()) == [-3.5, 3.5]
    assert sorted(lay.solid_white_offsets()) == [-7.0, 7.0]
    assert sorted(lay.yellow_offsets()) == [-0.15, 0.15]


def test_car_starts_in_right_lane():
    w = SimWorld(config=WorldConfig(npc_count=0))
    gt = w.ground_truth()
    assert gt["lane"] == 0
    assert gt["d_m"] == pytest.approx(-5.25, abs=1e-6)
    assert gt["lat_offset_m"] == pytest.approx(0.0, abs=1e-6)
    assert gt["heading_err_rad"] == pytest.approx(0.0, abs=1e-9)
    assert not gt["offroad"] and not gt["wrong_side"]
