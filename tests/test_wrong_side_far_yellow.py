"""A yellow line well beyond our own lane, which openpilot sees very clearly, is not the center line (2026-12-23, D150: the left
edge of an on-ramp merging from the right, 4.2-5.5 m to the right, disengaged openpilot on US-35 and braked 56 -> 32 km/h).
Real wrong-side cases have the yellow line as our own right line, or openpilot has lost the lane (probabilities <= 0.88)."""
import pytest

from opbridge.wrongway import WrongWay, WrongWayConfig, YellowLine

V = 15.0  # m/s


def first_alarm(y_m, lane, seconds=10.0, dt=0.1):
    ww = WrongWay()
    for i in range(int(seconds / dt) + 1):
        t = i * dt
        if ww.update(t, [YellowLine(y_m, 0.0, 300)], V, lane=lane(t) if callable(lane) else lane):
            return t
    return None


def test_d150_ramp_edge_beyond_a_clear_lane_is_skipped():
    assert first_alarm(-4.5, (2.10, 0.95)) is None


def test_without_lane_information_it_still_fires():
    assert first_alarm(-4.5, None) == pytest.approx(WrongWayConfig().hold_s, abs=0.11)


@pytest.mark.parametrize("prob", [0.3, 0.63, 0.88])
def test_lost_lane_still_fires(prob):
    """Both real wrong-side latches with the line that far out (11-27, 12-19) had probabilities of 0.03-0.88."""
    assert first_alarm(-4.6, (2.2, prob)) == pytest.approx(WrongWayConfig().hold_s, abs=0.11)


def test_yellow_line_as_our_own_right_line_still_fires():
    """11-27 (real): double yellow 2.1 m to the right of the car center, openpilot's right line 0.75-1.1 m."""
    for rl in (0.75, 1.1, 1.4, 1.6):
        assert first_alarm(-2.1, (rl, 0.95)) is not None


def test_skipped_pictures_do_not_reset_the_count():
    """Pictures in between where openpilot is unsure keep counting from the first one."""
    t = first_alarm(-4.6, lambda t: (2.2, 0.95 if int(t * 10) % 3 == 0 else 0.5))
    assert t is not None and t <= WrongWayConfig().hold_s + 0.31


def test_a_latched_alarm_is_not_cleared_by_far_pictures():
    ww = WrongWay()
    for i in range(30):
        ww.update(i * 0.1, [YellowLine(-1.5, 0.0, 300)], V)
    assert ww.active
    for i in range(30, 200):
        ww.update(i * 0.1, [YellowLine(-4.6, 0.0, 300)], V, lane=(2.2, 0.95))
    assert ww.active and ww.last == "far"
