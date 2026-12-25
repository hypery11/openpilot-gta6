"""In turns at night the optical flow drops out right after the car has moved off. The estimate then stayed near standstill while the car was
doing 15 km/h and more (2026-12-20, D66: 17 m counted, 36 m driven), so the bridge gave more throttle and steered from stop to stop."""
import pytest

from opbridge.state import MotionEstimator, SpeedCrossCheck, accel_bounds


def launch(turning: bool, seconds: float = 4.0, a: float = 1.5, thr: float = 0.4) -> tuple[float, float]:
    """Stands 2 s with flow, then drives off with a (m/s²) and without any flow; the model's odometry sees it. -> (estimate, truth)"""
    x, m, t, v = SpeedCrossCheck(mode="fill"), MotionEstimator(max_accel=5.0), 0.0, 0.0
    x.turning = turning
    for i in range(int((2.0 + seconds) / 0.05)):
        t += 0.05
        going = t > 2.0
        v = max(0.0, a * (t - 2.0)) if going else 0.0
        flow, co, out = (None, v, (thr, 0.0)) if going else (0.0, 0.1, (0.0, 0.0))
        q = x.carry_on(flow, m.speed.v, *out, 0.05)
        m.update(t, q if q is not None else x.check(flow, co, 0.4), 0.0, accel_bounds(*out))
    return m.m.v, v


def test_moving_off_into_a_turn_without_flow():
    est, true = launch(turning=True)
    assert est == pytest.approx(true, rel=0.15)


def test_outside_turns_nothing_changes():
    x, y = SpeedCrossCheck(mode="fill"), SpeedCrossCheck(mode="fill")
    y.turning = False
    for i in range(60):
        f = None if i % 3 else 10.0
        assert x.carry_on(f, 10.0, 0.2, 0.0, 0.05) == y.carry_on(f, 10.0, 0.2, 0.0, 0.05)
        assert x.check(f, 40.0, 0.4) == y.check(f, 40.0, 0.4)
    assert not x.turning  # off by default: on a sunny motorway the odometry read five times the true speed


def test_flow_still_comes_first_in_turns():
    x = SpeedCrossCheck(mode="fill")
    x.turning = True
    assert x.check(3.0, 9.0, 0.4) == 3.0 and x.check(0.0, 2.0, 0.4) == 0.0


def test_one_wild_odometry_value_is_not_used():
    x = SpeedCrossCheck(mode="fill")
    x.turning = True
    for _ in range(5):
        x.check(None, 4.0, 0.4)
    assert x.check(None, 15.0, 0.4) == pytest.approx(4.0)
