"""tools/recovery_sim.py: offline recovery simulation (GTA-style vehicle model + static obstacles + the real StuckRecovery)."""

import dataclasses
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))

import recovery_sim as rs  # noqa: E402
from opgta6.control.recovery import RecoveryConfig  # noqa: E402
from opgta6.sim.vehicle import VehicleParams  # noqa: E402


def _by_name():
    return {sc.name: sc for sc in rs.scenarios(VehicleParams())}


def test_escalation_frees_what_identical_attempts_cannot():
    scs = rs.scenarios(VehicleParams())
    base = RecoveryConfig(reverse_s=2.5, reverse_l2=0.6, reverse_blocked_s=2.0)  # configs/default.toml [recovery]
    old = rs.summary(rs.evaluate(dataclasses.replace(base, escalate=((1.0, 1.0, 1.0, 1.0),)), scs, hint=False), scs)
    new = rs.summary(rs.evaluate(base, scs), scs)
    n_old, ok_old, _ = old["all"]
    n_new, ok_new, att_new = new["all"]
    assert ok_new >= ok_old + 10
    assert ok_new >= n_new - 2  # only dead ends remain
    assert new["dead_end"][1] == 0
    assert new["parked"][2] == 1.0  # visible illegally parked car: goes around the correct side on the first try


def test_dead_end_gives_up_instead_of_ramming_forever():
    sc = _by_name()["dead_end"]
    r = rs.run(sc, RecoveryConfig(reverse_s=2.5, reverse_l2=0.6, reverse_blocked_s=2.0))
    assert r.gave_up and not r.freed and r.stuck == 3


def test_obstacle_side_hint_matches_the_obstacle_position():
    sc = _by_name()["parked o=1.2"]  # car ahead on the left (y > 0)
    from opgta6.sim.vehicle import Vehicle

    veh = Vehicle(VehicleParams())
    veh.set_center_pose(*sc.pose)
    assert rs._side_hint(veh, sc.obstacles[0]) == -1.0  # offset left -> go around to the right
    assert rs._side_hint(veh, rs.mirror(sc).obstacles[0]) == 1.0


def test_aeb_remembers_the_side_of_a_near_obstacle_for_stuck_recovery():
    from opbridge.aeb import Aeb, Obstacle

    def ob(gap, lat):
        return Obstacle("car", 0.9, gap, lat, "ground", (0.5, 0.5, 0.6, 0.6))

    a = Aeb()
    a.observe(0.0, [ob(3.0, 0.8)])  # 3 m ahead on the right
    a.observe(1.0, [])  # hidden by our own car
    assert a.stuck_side(5.0) == 1.0  # go around to the left
    assert a.stuck_side(10.5) is None  # too long ago
    a.observe(11.0, [ob(8.0, -1.0)])  # too far: doesn't count
    assert a.stuck_side(11.5) is None
    a.observe(12.0, [ob(2.0, 0.1)])  # straight ahead: no idea which way
    assert a.stuck_side(12.5) is None
    a.observe(13.0, [ob(2.0, -0.9)], forward=False)  # look-back view: not recorded
    assert a.stuck_side(13.5) is None
    a.observe(14.0, [ob(2.0, -0.9)])
    assert a.stuck_side(14.5) == -1.0
