"""The car pushes something along: it moves, so it is not "stuck", but it gets nowhere (2026-12-19, D20: 70 s behind a cabinet)."""
import pytest

from opbridge.supervisor import BlindBesideRoute, line_beside
from opbridge.turnassist import RouteFollower
from opgta6.control.recovery import RecoveryConfig, StuckRecovery

DT = 0.05
AHEAD = [(float(x), 0.0) for x in range(25)]


def _first(speed, throttle, seconds=12.0, fresh=True):
    """speed, throttle: functions of time -> time at which the recovery starts"""
    r = StuckRecovery(RecoveryConfig())
    for i in range(int(seconds / DT)):
        t = i * DT
        if r.update(100.0 + t, engaged=True, throttle_cmd=throttle(t), v_est=speed(t), k_target=0.0, v_fresh=fresh) is not None:
            return t
    return None


def test_pushing_a_cabinet_starts_the_recovery():
    t = _first(lambda t: 1.0 + 0.1 * (int(t * 4) % 2), lambda t: 0.5)
    assert t is not None and 3.5 <= t <= 4.5


@pytest.mark.parametrize("speed, throttle", [
    (lambda t: 1.0, lambda t: 0.3),  # weak throttle: may be a heavy truck, first more throttle
    (lambda t: 0.6 + 0.2 * t, lambda t: 0.5),  # heavy, but it gets going
    (lambda t: 6.0, lambda t: 0.5),  # normal driving
    (lambda t: 1.0, lambda t: 0.5 if t % 3 < 2 else 0.0),  # queueing: the throttle is released in between
])
def test_no_recovery(speed, throttle):
    assert _first(speed, throttle) is None


def test_old_speed_readings_do_not_count():
    assert _first(lambda t: 1.0, lambda t: 0.5, seconds=5.0, fresh=False) is None


def test_gives_up_after_the_usual_number_of_attempts():
    r, out, t = StuckRecovery(RecoveryConfig()), None, 100.0
    while t < 190.0 and not (out is not None and out.give_up):
        out = r.update(t, engaged=True, throttle_cmd=0.5, v_est=1.0, k_target=0.0)
        t += DT
    assert out is not None and out.give_up and r.count == r.cfg.max_attempts


def _follow(speed, seconds, held=False):
    f, thr = RouteFollower(), []
    for i in range(int(seconds / DT)):
        thr.append(f.step(10.0 + i * DT, AHEAD, speed(i * DT))[1])
        if held:
            f.release_boost()  # as DriveMixin does whenever it takes the throttle away
    return thr


def test_route_following_presses_harder_when_it_only_crawls():
    thr = _follow(lambda t: 1.0, 5.0)
    assert max(thr[: int(0.1 / DT)]) <= 0.3 and thr[-1] == pytest.approx(0.5)


def test_not_while_something_holds_the_car_and_not_once_it_moves():
    assert max(_follow(lambda t: 0.0, 6.0, held=True)) <= 0.3  # AEB or crossing traffic
    assert max(_follow(lambda t: 0.0, 6.0)) == pytest.approx(0.5)  # nothing holds it: uphill (tests/test_uphill_throttle.py)
    assert _follow(lambda t: 1.0 if t < 4.0 else min(3.6, 1.0 + 1.5 * (t - 4.0)), 7.0)[-1] <= 0.3


def test_a_line_that_lies_beside_the_car_still_counts():
    left = [(0.0, 0.0), (0.2, 1.0), (0.8, 4.0), (1.5, 8.0), (2.4, 12.0)]  # D20, t = 30.8 s
    assert line_beside(left) == pytest.approx(12.0)
    assert line_beside([(0.0, 0.0), (0.5, 0.5), (1.0, 1.0)]) is None  # a short stub says nothing
    assert line_beside([(0.0, 0.0), (-0.3, -1.0), (-4.0, -8.0)]) == pytest.approx(-8.0)
    rule = BlindBesideRoute()  # 11 m beside, then no longer ahead of us at all: the count goes on
    y = [11.0] * 4 + [line_beside(left)] * 4
    assert any(rule.update(100.0 + 0.5 * i, b, None, 3.0, True) for i, b in enumerate(y))
