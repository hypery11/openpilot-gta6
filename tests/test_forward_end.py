"""Straight on because the route was behind us: ends as soon as the line is ahead or beside us again (2026-12-19, D23)."""
import numpy as np

from opbridge.turnassist import ForwardEnd, route_bearing_deg, route_is_behind

RIGHT = np.array([[0.0, 0.0], [0.5, -4.0], [1.0, -8.0], [1.5, -14.0]])  # about 83 deg to the right
BEHIND = np.array([[0.0, 0.0], [-3.0, 0.2], [-8.0, 0.3], [-15.0, 0.4]])
BETWEEN = np.array([[0.0, 0.0], [-1.0, -4.0], [-2.0, -8.0], [-3.0, -12.0]])  # about 104 deg: neither "behind" nor "back"


def feed(e, line, t0, n, dt=0.1):
    return [e.update(t0 + i * dt, line) for i in range(n)]


def test_bearing():
    assert -90.0 < route_bearing_deg(RIGHT) < -75.0
    assert abs(route_bearing_deg(BEHIND)) > 170.0
    assert route_bearing_deg(np.array([[0.0, 0.0], [1.0, 0.0], [2.0, 0.0]])) is None  # too short to tell
    assert route_bearing_deg(None) is None
    assert not route_is_behind(None)


def test_ends_when_the_line_is_beside_us_again():
    out = feed(ForwardEnd(), RIGHT, 0.0, 12)
    assert not any(out[:6]) and out[8]


def test_goes_on_while_the_line_is_behind_or_unreadable():
    assert not any(feed(ForwardEnd(), BEHIND, 0.0, 120))
    assert not any(feed(ForwardEnd(), BETWEEN, 0.0, 120))
    assert not any(feed(ForwardEnd(), None, 0.0, 120))


def test_a_short_glimpse_does_not_count():
    e = ForwardEnd()
    assert not any(feed(e, RIGHT, 0.0, 4))
    assert not any(feed(e, BEHIND, 0.4, 2))
    assert not any(feed(e, RIGHT, 0.6, 5))


def test_the_same_reading_counts_once():
    e = ForwardEnd()
    assert not any(e.update(1.0, RIGHT) for _ in range(50))


def test_a_gap_in_the_readings():
    e = ForwardEnd()
    e.update(0.0, RIGHT)
    assert not e.update(0.5, None)
    assert e.update(1.0, RIGHT)  # covered for a moment: counts on
    e = ForwardEnd()
    e.update(0.0, RIGHT)
    assert not e.update(3.0, RIGHT)  # 3 s without a reading: starts over
