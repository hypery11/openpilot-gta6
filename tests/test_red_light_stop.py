"""Stopping at a red light: the speed tracker must not press the throttle while openpilot wants to stay stopped (opbridge/actuators.py)."""
import dataclasses

import pytest

from opbridge.actuators import SpeedTracker
from opgta6.control.recovery import StuckRecovery

# (speed m/s, openpilot's aTarget) every 0.05 s or so, from the recording opbridge_20261219_122011 at t = 63.3-65.3 s
STOP = [(5.03, -1.08), (3.94, -1.23), (2.83, -1.22), (1.5, -0.97), (0.55, -0.58), (0.0, -0.39), (0.0, -0.21), (0.0, -0.08), (0.0, 0.0)]


def _at_the_light(tracker):
    tracker.i = 0.29  # the throttle this car needs to hold its speed, learned before
    for _ in range(40):
        tracker.step(7.0, 0.0, 7.0, 0.05)
    tracker.i = 0.29
    return [(v, tracker.step(v, a, v, 0.05, a_meas=-2.0)) for v, a in STOP for _ in range(5)]


def test_no_throttle_while_openpilot_holds_the_car_at_a_red_light():
    assert [thr for v, (thr, _) in _at_the_light(SpeedTracker(throttle_max=0.5)) if v < 0.5] == [0.0] * 20


@pytest.mark.parametrize("wait_s", [0.5, 20.0])
def test_it_still_starts_when_openpilot_wants_to_go(wait_s):
    tr = SpeedTracker(throttle_max=0.5)
    _at_the_light(tr)
    for _ in range(int(wait_s / 0.05)):
        assert tr.step(0.0, -0.1, 0.0, 0.05) == (0.0, 0.0)
    assert tr.step(0.0, 0.8, 0.0, 0.05)[0] >= 0.26


# openpilot's aTarget every 0.05 s while waiting behind a car, opbridge_20261219_131106 at t = 177.4-179.1 s
WAIT = [-0.0512, -0.02, 0.0018, 0.0018, -0.0055, -0.0036, -0.0022, -0.0041, -0.0038, 0.0015, -0.0032, -0.0039, 0.0014, 0.0014, 0.0029, 0.0029, 0.0029, 0.0007]


def _wait_behind_a_car(tracker, recovery):
    """(strongest throttle, recovery started) while the plan flickers around zero for 10 s with the car standing still."""
    tracker.i, top, t = 0.335, 0.0, 0.0
    for k in range(200):
        thr, _ = tracker.step(0.0, WAIT[k % len(WAIT)], 0.0, 0.05)
        top, t = max(top, thr), t + 0.05
        if recovery.update(t, engaged=True, throttle_cmd=thr, v_est=0.0, k_target=0.0) is not None:
            return top, True
    return top, False


def test_waiting_behind_a_car_is_not_being_stuck():
    assert _wait_behind_a_car(SpeedTracker(throttle_max=0.5), StuckRecovery()) == (0.0, False)


def test_the_old_rule_reversed_there():
    old = SpeedTracker(throttle_max=0.5)
    old.cfg = dataclasses.replace(old.cfg, start_accel=1e-9)
    top, reversed_ = _wait_behind_a_car(old, StuckRecovery())
    assert top > 0.3 and reversed_


def test_a_car_held_by_an_obstacle_still_recovers():
    tr, rec, t = SpeedTracker(throttle_max=0.5), StuckRecovery(), 0.0
    for _ in range(100):
        t += 0.05
        if rec.update(t, engaged=True, throttle_cmd=tr.step(0.0, 1.0, 0.0, 0.05)[0], v_est=0.0, k_target=0.0) is not None:
            return
    raise AssertionError("no recovery although openpilot asked for 1 m/s² for 5 s")
