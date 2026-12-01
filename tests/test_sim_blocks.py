"""Simulator static obstacles (--block): stop the car, count a single collision, render as grey boxes."""

import numpy as np

from opgta6.sim.render import Renderer, RenderParams
from opgta6.sim.vehicle import VehicleParams
from opgta6.sim.world import SimWorld, WorldConfig


def test_block_stops_the_car_and_counts_one_collision():
    w = SimWorld(vehicle=VehicleParams(), config=WorldConfig(npc_count=0, blocks=((15.0, 0.0, 0.8, 0.8, 1.0),)))
    s0 = w.s
    for _ in range(int(12 / 0.01)):
        w.step(0.01, 0.0, 0.6, 0.0)  # keep the throttle on
    assert w.collisions == 1
    assert abs(w.ego.s.v) < 0.3  # pinned in place, so recovery will detect "stuck"
    assert 10.0 < w.s - s0 < 15.0  # stopped in front of the bollard
    gt = w.gt() if hasattr(w, "gt") else None
    if isinstance(gt, dict) and "collision" in gt:
        assert gt["collision"]


def test_block_is_drawn_as_a_plain_gray_box_ahead():
    vp = VehicleParams()
    w0 = SimWorld(vehicle=vp, config=WorldConfig(npc_count=0))
    w1 = SimWorld(vehicle=vp, config=WorldConfig(npc_count=0, blocks=((14.0, 0.0, 0.8, 0.8, 1.0),)))
    r = Renderer(w0.course, 640, 360, "chase", RenderParams(texture=False), vp)
    a = r.render(w0.render_view()).astype(int)
    b = r.render(w1.render_view()).astype(int)
    diff = np.abs(a - b).sum(axis=2) > 30
    ys, xs = np.nonzero(diff)
    assert len(xs) > 30  # visible
    assert abs(xs.mean() - 320) < 40  # in the middle of the frame (straight ahead)
    px = b[ys, xs]
    assert (np.abs(px[:, 0] - px[:, 2]) < 25).mean() > 0.8  # grey: no red tail lights or blue windows
