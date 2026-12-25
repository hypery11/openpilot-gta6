"""openpilot drives without seeing a lane while the GPS line runs beside the car (opbridge/supervisor.py: BlindBesideRoute)."""
import pytest

from opbridge.supervisor import BlindBesideRoute, line_beside, route_shift

# GPS lines in metres (forward, left) read from opbridge_20261219_160144, t = 34-121 s: our truck on the sidewalk
SIDEWALK = [
    [(0.0, 0.0), (0.8, 0.6), (1.6, 1.2), (2.4, 1.8), (3.2, 2.5), (4.0, 3.1), (4.8, 3.7), (5.6, 4.3), (6.5, 4.7), (7.4, 5.1), (8.3, 5.5), (9.2, 6.0), (10.1, 6.4), (11.0, 6.9), (11.8, 7.5), (12.7, 8.0)],
    [(0.0, 0.0), (0.6, 0.9), (1.1, 1.7), (1.7, 2.6), (2.3, 3.5), (2.9, 4.3), (3.4, 5.2), (4.2, 5.8), (5.1, 6.3), (6.0, 6.8), (6.9, 7.3), (7.8, 7.8), (8.7, 8.4), (9.5, 8.9), (10.4, 9.5), (11.3, 10.1)],
    [(0.0, 0.0), (0.5, 0.9), (0.9, 1.8), (1.4, 2.7), (1.9, 3.6), (2.3, 4.5), (2.8, 5.4), (3.2, 6.3), (3.7, 7.3), (4.2, 8.2), (4.6, 9.1), (5.4, 9.7), (6.3, 10.3), (7.1, 10.8), (8.0, 11.4), (8.8, 12.0)],
    [(0.0, 0.0), (0.6, 0.8), (1.2, 1.7), (1.8, 2.5), (2.4, 3.3), (3.0, 4.1), (3.6, 5.0), (4.3, 5.7), (5.1, 6.4), (5.8, 7.1), (6.6, 7.8), (7.4, 8.4), (8.1, 9.1), (8.9, 9.8), (9.7, 10.4), (10.5, 11.0)],
    [(0.0, 0.0), (0.4, 0.9), (0.9, 1.9), (1.3, 2.8), (1.7, 3.7), (2.1, 4.7), (2.6, 5.6), (3.0, 6.5), (3.4, 7.5), (3.8, 8.4), (4.5, 9.1), (5.2, 9.8), (6.1, 10.4), (7.0, 10.9), (7.8, 11.5), (8.6, 12.2)],
    [(0.0, 0.0), (0.8, 0.7), (1.6, 1.4), (2.3, 2.1), (3.1, 2.7), (3.9, 3.4), (4.7, 4.1), (5.4, 4.8), (6.2, 5.5), (7.0, 6.2), (7.8, 6.8), (8.5, 7.5), (9.3, 8.2), (10.1, 8.9), (10.9, 9.6), (11.6, 10.3)],
    [(0.0, 0.0), (0.7, 0.7), (1.4, 1.5), (2.0, 2.2), (2.7, 3.0), (3.4, 3.7), (4.1, 4.5), (4.8, 5.2), (5.5, 6.0), (6.1, 6.7), (6.8, 7.5), (7.6, 8.0), (8.5, 8.5), (9.4, 9.1), (10.1, 9.7), (10.7, 10.5)],
]
STRAIGHT = [(float(x), 0.3) for x in range(16)]


def _run(samples, blind=True, strip=None, step=0.5):
    """samples: (sideways position of the line m, speed m/s) -> index of the first hand-over"""
    rule = BlindBesideRoute()
    return next((i for i, (y, v) in enumerate(samples) if rule.update(100.0 + i * step, y, strip, v, blind)), None)


def test_the_sidewalk_lines_are_beside_us_although_they_give_no_shift():
    assert all(route_shift(p) is None for p in SIDEWALK)
    assert sum((line_beside(p) or 0.0) >= 4.0 for p in SIDEWALK) >= 5


def test_hands_over_after_two_and_a_half_seconds_of_driving():
    assert _run([(0.3, 6.0)] * 4 + [(5.0, 6.0)] * 10) in (8, 9)


def test_standing_still_neither_counts_nor_starts_over():
    assert _run([(5.0, 0.0)] * 60) is None
    assert _run([(5.0, 3.0)] * 4 + [(5.0, 0.0)] * 20 + [(5.0, 3.0)] * 4) is not None


@pytest.mark.parametrize("samples", [
    [(line_beside(STRAIGHT), 8.0)] * 30,  # on the line
    [(5.0, 15.0)] * 30,  # too fast to steer across
    [(5.0, 6.0), (5.0, 6.0), (None, 6.0)] * 10,  # unreadable in between
    [(5.0, 6.0), (5.0, 6.0), (-5.0, 6.0), (-5.0, 6.0)] * 8,  # jumps from side to side
])
def test_no_hand_over(samples):
    assert _run(samples) is None


def test_not_while_a_lane_is_in_sight():
    assert _run([(5.0, 6.0)] * 30, blind=False) is None


def test_a_median_before_a_line_on_the_right_is_left_to_route_side():
    assert _run([(-5.0, 6.0)] * 30, strip=2.0) is None
    assert _run([(-5.0, 6.0)] * 30, strip=0.2) is not None
    assert _run([(5.0, 6.0)] * 30, strip=2.0) is not None  # back from the sidewalk: always


def test_the_same_reading_counts_once_and_gaps_start_over():
    rule = BlindBesideRoute()
    assert not any(rule.update(100.0, 5.0, None, 6.0, True) for _ in range(500))
    rule = BlindBesideRoute()
    assert not any(rule.update(100.0 + 2.0 * i, 5.0, None, 6.0, True) for i in range(20))


def test_short_or_missing_lines():
    assert line_beside(None) is None
    assert line_beside([(0.0, 0.0)]) is None
    assert line_beside([(0.0, 0.0), (2.0, 1.0)]) is None
    assert line_beside([(0.0, 0.0), (4.0, 4.0)]) == pytest.approx(3.0)
