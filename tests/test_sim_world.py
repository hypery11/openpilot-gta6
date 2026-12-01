"""Simulated world: deterministic closed loop (with delays) over a full lap, NPC car following, lead-car ground truth, collision / off-road / lap events, camera lag."""

import math
from collections import deque

import pytest

from opgta6.protocol import Pad
from opgta6.sim.course import Course
from opgta6.sim.gt_driver import GtDriver
from opgta6.sim.world import SimWorld, WorldConfig, obb_overlap

DT = 1.0 / 120.0


@pytest.fixture(scope="module")
def course():
    return Course.default()


def test_full_lap_with_latency_stays_in_lane(course):
    """Ground-truth pure pursuit with 100 ms command delay and 60 ms observation delay (same as the real-time simulator defaults) -> stays in the lane for the whole lap."""
    w = SimWorld(course, config=WorldConfig(npc_count=0))
    drv = GtDriver(course, target_speed=20.0)
    cmd_q: deque[Pad] = deque([Pad()] * 12)  # 100 ms input delay
    obs_q: deque[dict] = deque([w.ground_truth()] * 7)  # about 60 ms observation delay
    max_lat, offroad, t = 0.0, 0, 0.0
    start = w.s
    while t < 600.0:
        obs_q.append(w.ground_truth())
        cmd_q.append(drv.compute(obs_q.popleft()))
        w.step_pad(DT, cmd_q.popleft())
        t += DT
        if w.ego.s.v > 3.0:
            max_lat = max(max_lat, abs(w.lat_offset))
        offroad += w.offroad
        if w.lap >= 1 and w.s >= start:
            break
    print(f"one lap {t:.1f} s, max |lateral error| {max_lat:.3f} m")
    assert w.lap == 1 and offroad == 0 and w.collisions == 0
    assert max_lat < 1.0
    assert w.odometer == pytest.approx(course.length, rel=0.01)


def test_npc_follow_without_collision_and_slow_in_curves(course):
    w = SimWorld(course, config=WorldConfig(npc_count=8, seed=7))
    tr = w.traffic
    lay = course.layout
    # same lane: slow car ahead, fast car 20 m behind
    a, b = tr.npcs[0], tr.npcs[1]
    for npc, s, v_des in ((a, 1250.0, 9.0), (b, 1230.0, 20.0)):  # start on a straight; ahead in order: R120 S-bend, R60, R30, R40
        npc.s, npc.direction, npc.lane, npc.d, npc.v_des, npc.v = s, 1, 0, lay.lane_center(0, 1), v_des, v_des
        tr._update_pose(npc)
    w.reset_ego(500.0, 1, 0.0)  # keep the ego car out of the way
    min_gap = 1e9
    for _ in range(int(60 / DT)):
        w.step(DT, 0.0, 0.0, 1.0)  # ego car stays stopped (brake held)
        gap = (a.s - b.s) % course.length - tr.p.length
        min_gap = min(min_gap, gap)
        k = course.curvature(b.s)
        if abs(k) > 1e-6:
            assert b.v <= math.sqrt(tr.p.lat_accel_max / abs(k)) + 0.5
    print(f"min gap {min_gap:.2f} m")
    assert min_gap > 2.0
    for npc in tr.npcs:
        assert 0.0 <= npc.v <= npc.v_des + 1e-6


def test_lead_truth_and_ttc(course):
    w = SimWorld(course, config=WorldConfig(npc_count=1, seed=0))
    npc = w.traffic.npcs[0]
    npc.s, npc.direction, npc.lane, npc.d = w.s + 30.0, 1, 0, course.layout.lane_center(0, 1)
    npc.v = npc.v_des = 10.0
    w.traffic._update_pose(npc)
    w.ego.s.v = 15.0
    lead = w.ground_truth()["lead"]
    gap = 30.0 - 0.5 * (4.6 + 4.5)
    assert lead["id"] == npc.id and lead["dist_m"] == pytest.approx(gap, abs=1e-3)
    assert lead["ttc_s"] == pytest.approx(gap / 5.0, rel=1e-3) and lead["rel_v"] == pytest.approx(-5.0)
    npc.lane, npc.d = 1, course.layout.lane_center(1, 1)  # moved to the left lane -> no longer the lead car
    w.traffic._update_pose(npc)
    assert w.ground_truth()["lead"] is None


def test_collision_event_and_response(course):
    w = SimWorld(course, config=WorldConfig(npc_count=1, seed=0))
    npc = w.traffic.npcs[0]
    npc.s, npc.direction, npc.lane, npc.d, npc.v, npc.v_des = w.s + 8.0, 1, 0, course.layout.lane_center(0, 1), 3.0, 3.0
    w.traffic._update_pose(npc)
    w.ego.s.v = 15.0
    events = []
    for _ in range(120):
        w.step(DT, 0.0, 0.0, 0.0)
        events += w.events
    assert f"collision:npc{npc.id}" in events and w.collisions == 1
    assert w.ego.s.v <= 3.5  # cannot pass through after the collision
    hit, *_ = obb_overlap(*w.ego.center(), w.ego.s.psi, 4.6, 1.9, npc.x, npc.y, npc.psi, 4.5, 1.85)
    assert not hit or w.ground_truth()["collision"]


def test_offroad_and_wrong_side_events(course):
    w = SimWorld(course, config=WorldConfig(npc_count=0))
    x, y, psi = course.pose(w.s + 5.0, -9.0)  # off-road on the right (sidewalk / grass)
    w.ego.set_center_pose(x, y, psi, 5.0)
    w.step(DT, 0.0, 0.0, 0.0)
    g = w.ground_truth()
    assert g["offroad"] and "offroad_enter" in g["events"] and g["lane"] is None
    x, y, psi = course.pose(w.s + 5.0, 1.75)  # oncoming lane
    w.ego.set_center_pose(x, y, psi, 5.0)
    w.step(DT, 0.0, 0.0, 0.0)
    g = w.ground_truth()
    assert not g["offroad"] and g["wrong_side"] and g["lane"] == -1 and "offroad_exit" in g["events"]
    assert g["lat_offset_m"] == pytest.approx(1.75 + 5.25, abs=0.1)


def test_lap_counter_across_seam(course):
    w = SimWorld(course, config=WorldConfig(npc_count=0, start_s=course.length - 30.0, start_speed=15.0))
    seen = []
    for _ in range(int(4.0 / DT)):
        w.step(DT, 0.0, 0.3, 0.0)
        seen += w.events
    assert "lap" in seen and w.lap == 1 and w.s < 60.0
    assert w.ground_truth()["progress_m"] == pytest.approx(course.length + w.s)


def test_chase_camera_yaw_lag(course):
    w = SimWorld(course, config=WorldConfig(npc_count=0, camera="chase"))
    for _ in range(int(4.0 / DT)):  # constant 10 m/s, fixed steering, turning left
        w.ego.s.v = 10.0
        w.step(DT, -0.2, 0.0, 0.0)
    r = w.ego.s.yaw_rate
    lag = math.remainder(w.ego.s.psi - w.cam_yaw, 2 * math.pi)
    assert lag == pytest.approx(r * 0.25, rel=0.05)  # first-order lag steady-state offset = yaw rate × τ
    w2 = SimWorld(course, config=WorldConfig(npc_count=0, camera="hood"))
    for _ in range(120):
        w2.ego.s.v = 10.0
        w2.step(DT, -0.2, 0.0, 0.0)
    assert w2.cam_yaw == w2.ego.s.psi  # hood camera is rigidly fixed


def test_right_stick_look_rotates_camera(course):
    w = SimWorld(course, config=WorldConfig(npc_count=0))
    for _ in range(60):
        w.step(DT, 0.0, 0.0, 0.0, rx=1.0)  # right stick pushed right -> look right
    assert w.look == pytest.approx(-math.radians(90.0), abs=math.radians(2.0))
    for _ in range(240):
        w.step(DT, 0.0, 0.0, 0.0, rx=0.0)
    assert abs(w.look) < math.radians(2.0)
