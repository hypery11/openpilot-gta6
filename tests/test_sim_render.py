"""Simulator rendering: 1280×720 render time (median < 33 ms), HUD minimap geometry, camera geometry, and sample frame output.

Sample frames go to logs/sim_samples/ (chase + hood cameras; straight / left and right bends / S-bend / city; NV12 round-trip versions),
with meta.json holding camera intrinsics, minimap geometry and per-frame ground truth for perception development.
"""

import json
import math
import time
from pathlib import Path

import cv2
import numpy as np
import pytest

from opgta6.sim.course import Course
from opgta6.sim.gt_driver import GtDriver
from opgta6.sim.minimap import minimap_geometry
from opgta6.sim.render import Renderer
from opgta6.sim.world import SimWorld, WorldConfig
from opgta6.types import Frame, bgr_to_nv12
from opgta6.protocol import FMT_NV12

OUT = Path(__file__).resolve().parents[1] / "logs" / "sim_samples"
DT = 1.0 / 120.0

# (name, capture point s (m), approach speed m/s)
SCENES = [
    ("straight", 700.0, 18.0),
    ("left_sweeper_r300", 1100.0, 18.0),
    ("s_bend_r120", 1485.0, 15.0),
    ("city_left_r30", 1958.0, 8.0),
    ("right_turn_r40", 2232.0, 9.0),
    ("s_bend_r80", 3700.0, 13.0),
]


@pytest.fixture(scope="module")
def course():
    return Course.default()


def _drive_to(world: SimWorld, drv: GtDriver, s_target: float, v0: float, approach: float = 120.0) -> None:
    """Start at s_target - approach and drive to s_target with the ground-truth driver (no delay), so camera lag and steering are in a natural state."""
    world.reset_ego(s_target - approach, 0, v0)
    drv.target_speed = v0
    for _ in range(int(60 / DT)):
        g = world.ground_truth()
        world.step_pad(DT, drv.compute(g))
        if (world.s - s_target) % world.course.length < 5.0:
            break


def _place_npcs(world: SimWorld) -> None:
    """Place NPCs ahead of the ego car: lead car in the same lane at 32 m, left lane at 60 m, oncoming at 95 m."""
    tr = world.traffic
    lay = world.course.layout
    spots = [(32.0, 0, 1), (60.0, 1, 1), (95.0, 0, -1), (140.0, 0, 1)]
    for npc, (ds, lane, direction) in zip(tr.npcs, spots):
        npc.s = (world.s + ds) % world.course.length
        npc.direction, npc.lane = direction, lane
        npc.d = lay.lane_center(lane, direction)
        npc.accel = -2.0 if (lane == 0 and direction > 0 and ds < 40) else 0.0  # lead car shows brake lights
        tr._update_pose(npc)


def test_render_time_1280x720(course):
    world = SimWorld(course, config=WorldConfig(npc_count=6, seed=3))
    drv = GtDriver(course, target_speed=18.0)
    world.reset_ego(650.0, 0, 15.0)
    medians = {}
    for cam in ("chase", "hood"):
        r = Renderer(course, 1280, 720, cam)
        rounds_r, rounds_rn = [], []
        for _ in range(3):  # other people's builds may be running on the machine: repeat three rounds and take the median
            t_r, t_rn = [], []
            for k in range(90):
                for _ in range(4):
                    world.step_pad(DT, drv.compute(world.ground_truth()))
                if k % 30 == 0:
                    _place_npcs(world)
                t0 = time.perf_counter()
                img = r.render(world.render_view())
                t1 = time.perf_counter()
                bgr_to_nv12(img)
                t2 = time.perf_counter()
                t_r.append((t1 - t0) * 1e3)
                t_rn.append((t2 - t0) * 1e3)
            rounds_r.append(float(np.median(t_r[5:])))
            rounds_rn.append(float(np.median(t_rn[5:])))
        medians[cam] = (float(np.median(rounds_r)), float(np.median(rounds_rn)))
        print(
            f"\n[{cam}] 1280x720 render median {medians[cam][0]:.2f} ms (three rounds {', '.join(f'{x:.2f}' for x in rounds_r)}); "
            f"render + NV12 {medians[cam][1]:.2f} ms -> about {1000 / medians[cam][1]:.0f} fps"
        )
    for cam, (m_r, m_rn) in medians.items():
        assert m_rn < 33.0, f"{cam} render + NV12 median {m_rn:.1f} ms >= 33 ms"


def test_minimap_hud_geometry(course):
    world = SimWorld(course, config=WorldConfig(npc_count=0))
    world.reset_ego(700.0, 0, 0.0)  # main straight: the route is a straight line pointing up on the minimap
    r = Renderer(course, 1280, 720, "chase")
    img = r.render(world.render_view()).copy()
    g = minimap_geometry(1280, 720)
    assert (g.x0, g.y0, g.x1, g.y1) == (19, 526, 224, 698)  # x ∈ [0.015, 0.175]、y ∈ [0.73, 0.97]
    assert g.meters_per_px == pytest.approx(1.5)
    assert g.arrow_u == pytest.approx(19 + 0.5 * 205) and g.arrow_v == pytest.approx(526 + 0.62 * 172)
    exact = np.all(img == np.array([200, 64, 255], np.uint8), axis=2)  # RGB(255, 64, 200)
    inside = np.zeros_like(exact)
    inside[g.y0 : g.y1, g.x0 : g.x1] = True
    assert exact[inside].sum() > 500 and exact[~inside].sum() == 0
    # line width = 1.2% of frame height (8.64 px): integrate "pink coverage" along the row 40 px above the arrow (anti-aliased edges count partially)
    row = int(g.arrow_v) - 40
    seg = img[row, g.x0 : g.x1].astype(float)
    road = np.array([186, 182, 178], float)  # grey road on both sides of the route
    pink = np.array([200, 64, 255], float)
    frac = np.clip(((seg - road) @ (pink - road)) / ((pink - road) @ (pink - road)), 0, 1)
    resid = np.linalg.norm(seg - road - frac[:, None] * (pink - road), axis=1)
    frac[resid > 25.0] = 0.0  # only count pixels on the grey-road-to-pink blend line (dark background excluded)
    width = frac.sum()
    print(f"route width {width:.2f} px (target {0.012 * 720:.2f})")
    assert width == pytest.approx(0.012 * 720, abs=0.6)
    # the route follows the center of our two lanes (3.5 m right of the center line); the arrow (car at right-lane center, -5.25 m) is 1.75 m = 1.17 px further right
    center = (frac * np.arange(len(frac))).sum() / width + g.x0 + 0.5
    assert center == pytest.approx(g.arrow_u - 1.75 / 1.5, abs=0.5)
    # player arrow (white) at (0.5, 0.62)
    ay, ax = int(round(g.arrow_v)), int(round(g.arrow_u))
    patch = img[ay - 3 : ay + 4, ax - 3 : ax + 4].astype(int)
    assert (patch.min(axis=2) > 200).sum() >= 10


def test_camera_geometry_hood(course):
    """Hood camera on a straight: the right white line and double yellow line 15 m ahead must project onto computable pixels."""
    world = SimWorld(course, config=WorldConfig(npc_count=0, camera="hood"))
    world.reset_ego(700.0, 0, 0.0)
    r = Renderer(course, 1280, 720, "hood")
    img = r.render(world.render_view())
    f = 640.0 / math.tan(math.radians(30.0))
    z = 15.0
    # camera at the front of the car (2.3 m ahead of body center), ego at -5.25 m; right white line -7.0 m -> 1.75 m to the right; inner yellow line -0.15 m -> 5.1 m to the left
    v = int(round(360 + f * 1.2 / z))
    u_white = int(round(640 + f * 1.75 / z))
    u_yellow = int(round(640 - f * 5.10 / z))
    w = img[v, u_white].astype(int)
    y = img[v, u_yellow].astype(int)
    assert w.min() > 170, w
    assert y[2] > 170 and y[1] > 140 and y[0] < 110, y
    # horizon: hood camera pitch 0 -> horizon at the vertical center of the frame
    assert r.cam.horizon_v == pytest.approx(360.0)


def test_save_sample_frames(course):
    OUT.mkdir(parents=True, exist_ok=True)
    world = SimWorld(course, config=WorldConfig(npc_count=4, seed=1))
    drv = GtDriver(course)
    renderers = {cam: Renderer(course, 1280, 720, cam) for cam in ("chase", "hood")}
    meta = {
        "note": "opgta6.sim sample frames; gt fields and sign conventions are in SimWorld.ground_truth() in opgta6/sim/world.py",
        "resolution": [1280, 720],
        "cameras": {cam: r.cam.describe() for cam, r in renderers.items()},
        "minimap": minimap_geometry(1280, 720).__dict__,
        "samples": [],
    }
    for name, s, v in SCENES:
        _drive_to(world, drv, s, v)
        _place_npcs(world)
        gt = world.ground_truth()
        for cam, r in renderers.items():
            world.cam_spec = r.spec
            img = r.render(world.render_view())
            fn = f"{cam}_{name}.png"
            cv2.imwrite(str(OUT / fn), img)
            meta["samples"].append({"file": fn, "camera": cam, "scene": name, "gt": gt})
            assert img.shape == (720, 1280, 3)
            if name == "straight":
                # perception actually receives NV12: save a round-tripped version
                fr = Frame(1, 0, 1280, 720, FMT_NV12, bgr_to_nv12(img))
                cv2.imwrite(str(OUT / f"{cam}_{name}_nv12.png"), fr.bgr())
    (OUT / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1, default=float))
    files = sorted(p.name for p in OUT.glob("*.png"))
    print("\nSample frames: " + ", ".join(files))
    assert len(files) >= 2 * len(SCENES) + 2
