"""A car that stands cannot have changed to the wrong side: the rule also needs some metres driven (2026-12-20, D66: standing at a red light,
white lines in yellow lamp light read as a yellow line on the right; the bridge took the wheel from openpilot and turned from the wrong lane)."""
import pytest

from opbridge.wrongway import WrongWay, WrongWayConfig, YellowLine

RIGHT, LEFT = [YellowLine(-4.4, 0.0, 300)], [YellowLine(2.0, 0.0, 300)]


def first_alarm(speed, seconds=20.0, lines=RIGHT, dt=0.1):
    """speed: m/s, or a function of time -> time of the first alarm, None = none."""
    ww = WrongWay()
    for i in range(int(seconds / dt) + 1):
        t = i * dt
        if ww.update(t, lines, speed(t) if callable(speed) else speed):
            return t
    return None


def test_standing_never_raises_it():
    assert first_alarm(0.0, 60.0) is None


def test_braking_to_a_stop_as_in_d66_does_not_raise_it():
    assert first_alarm(lambda t: max(0.0, 3.0 - 2.5 * t), 60.0) is None  # 11 km/h, stopped after 1.8 m


@pytest.mark.parametrize("kph", [10.0, 20.0, 40.0, 100.0])
def test_driving_is_as_fast_as_before(kph):
    assert first_alarm(kph / 3.6) == pytest.approx(WrongWayConfig().hold_s, abs=0.11)


def test_driving_off_on_the_wrong_side_raises_it_after_a_few_metres():
    t = first_alarm(lambda t: max(0.0, t - 5.0))  # stands 5 s, then 1 m/s²
    assert 7.0 < t < 8.0  # 3 m at 7.45 s


def test_metres_count_only_while_the_line_is_seen():
    ww = WrongWay()
    for i in range(10):
        ww.update(0.1 * i, RIGHT, 2.0)  # 1.8 m
    ww.update(1.0, LEFT, 2.0)
    for i in range(11, 40):
        assert not ww.update(0.1 * i, RIGHT, 0.2)  # 0.6 m: the metres from before do not count


def test_unknown_speed_and_a_gap_between_pictures():
    ww = WrongWay()
    assert not ww.update(0.0, RIGHT) and ww.update(1.3, RIGHT)  # no speed given: as before
    ww = WrongWay()
    ww.update(0.0, RIGHT, 2.0)
    assert not ww.update(30.0, RIGHT, 2.0)  # no pictures for 30 s: that is not 60 m driven with the line in sight


def test_once_raised_it_stays_while_standing():
    ww = WrongWay()
    for i in range(20):
        ww.update(0.1 * i, RIGHT, 5.0)
    assert ww.active and ww.update(3.0, RIGHT, 0.0) and ww.update(10.0, RIGHT, 0.0)
