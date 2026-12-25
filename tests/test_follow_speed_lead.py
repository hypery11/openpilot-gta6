"""Route following allows for the delay between pedals and speed (2026-12-20, D73: 2 to 15 km/h and back every 3 s at a target of 9)."""
import numpy as np
import pytest

from opbridge.state import SpeedFilter, accel_bounds
from opbridge.turnassist import FollowConfig, RouteFollower

A = np.linspace(0.0, np.pi / 2, 40)[1:]
BEND = np.r_[np.c_[np.linspace(0, 4, 9), np.zeros(9)], np.c_[4 + 8 * np.sin(A), 8 * (1 - np.cos(A))]]  # target 9 km/h = 2.5 m/s
DT = 0.05


def _run(lead, v0, seconds=15.0, engine=1.0, uphill=0.0, held=None):
    """A car whose speed answers 0.45 s late, seen through the real speed filter. Returns speed and pedals."""
    f, v, sent, out = RouteFollower(FollowConfig(speed_lead_s=lead)), v0, [(0.0, 0.0)] * 9, []
    seen = SpeedFilter(5, 5.0)
    for i in range(int(seconds / DT)):
        _, thr, brk = f.step(i * DT, BEND, seen.update(v, i * DT, accel_bounds(*sent[-1])), 0.0, sent[-1])
        if held is not None and i * DT < held:  # AEB holds the car
            thr, brk = 0.0, 0.0
            f.release_boost()
        sent.append((thr, brk))
        thr, brk = sent[-10]
        v = max(0.0, v + DT * (engine * 8.8 * thr**0.4 - (engine * 16.9 * brk**1.5 + 2.7 + uphill) * min(1.0, v / 0.3) - 0.3 * v))
        out.append((v, *sent[-1]))
    return np.array(out)


@pytest.mark.parametrize("v0", [0.0, 2.5, 7.5])
def test_speed_settles_instead_of_swinging(v0):
    new = _run(0.45, v0)[100:]
    assert np.ptp(new[:, 0]) < 0.4 and 2.0 < new[:, 0].mean() < 3.3 and new[:, 2].max() == 0.0


def test_the_fault_without_it():
    old = _run(0.0, 7.5)[100:]
    assert np.ptp(old[:, 0]) > 2.0 and old[:, 1].max() > 0.4 and old[:, 2].max() > 0.2  # full throttle and brake in turn


@pytest.mark.parametrize("engine, uphill", [(0.6, 0.0), (0.8, 1.0), (1.0, 1.0)])
def test_a_car_unlike_the_model_still_gets_to_speed(engine, uphill):
    new = _run(0.45, 0.0, 25.0, engine, uphill)
    assert new[300:, 0].min() > 1.6 and np.ptp(new[300:, 0]) < 1.0


def test_still_slows_down_for_the_corner():
    old, new = _run(0.0, 7.5), _run(0.45, 7.5)
    assert new[:6, 2].min() > 0.3 and new[40, 0] < old[40, 0] + 1.5 and new[40, 0] < 4.0


def test_counts_the_pedals_that_were_really_sent():
    new = _run(0.45, 0.0, 6.0, held=3.0)
    assert new[:60, 0].max() == 0.0 and new[60, 1] == pytest.approx(0.26) and new[:, 0].max() < 4.5


def _handover(watch):
    """openpilot brakes for 1 s, then route following takes over: what the follower does first."""
    f, v = RouteFollower(), 5.0
    for i in range(20):
        v -= 0.1
        if watch:
            f.watch(i * DT, v, 0.0, 0.25)
    f.reset()
    return f.step(1.0, BEND, v, 0.0, (0.0, 0.25)), f


def test_knows_the_brake_of_openpilot_after_the_hand_over():
    (_, thr, brk), _ = _handover(False)
    (_, thr_w, brk_w), f = _handover(True)
    assert brk > 0.0 or thr < 0.2
    assert brk_w == 0.0 and thr_w > thr  # the brake already sent is enough
    lead = f.watch(1.0, 3.0, 0.0, 0.25)
    assert lead < -0.5 and f.watch(1.0, 3.0, 0.5, 0.0) == lead  # same moment: counted once


def test_starts_afresh_after_a_gap():
    f = RouteFollower()
    for i in range(20):
        f.watch(i * DT, 5.0, 0.0, 0.3)
    assert f.watch(0.95, 5.0, 0.0, 0.3) < -0.5 and f.watch(9.0, 2.0, 0.0, 0.3) == 0.0
