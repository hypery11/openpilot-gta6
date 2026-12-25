"""GPS line shifted far to the right of the car = wrong carriageway (opbridge/supervisor.py: RouteSide)."""
from pathlib import Path

import numpy as np
import pytest

from opbridge.supervisor import RouteSide, route_shift
from opgta6.vision.minimap import MinimapConfig, MinimapRoute

# GPS lines in metres (forward, left), read again from recordings
# opbridge_20261219_122705, t = 60-67 s: past the junction, in the oncoming lanes
ONCOMING = [
    [(0, 0), (1, -0.2), (2, -0.4), (2.7, -1), (3.5, -1.7), (3.7, -2.6), (4.6, -3), (5.5, -3.5), (6.5, -3.7), (7.5,
     -3.8), (8.5, -3.7), (9.5, -3.7), (10.5, -3.5), (11.5, -3.4), (12.5, -3.2), (13.5, -3)],
    [(0, 0), (0.9, -0.5), (1.8, -1), (2.5, -1.7), (3.2, -2.5), (4, -3.2), (4.7, -3.9), (5.2, -4.8), (6.1, -5.2), (7.1,
     -5.3), (8.1, -5.4), (9.2, -5.4), (10.2, -5.4), (11.2, -5.4), (12.2, -5.4), (13.3, -5.3)],
    [(0, 0), (0.8, -0.7), (1.6, -1.4), (2.3, -2), (3.1, -2.7), (3.9, -3.4), (4.7, -4.1), (5.4, -4.8), (6.4, -5), (7.5,
     -5), (8.5, -4.9), (9.5, -4.9), (10.6, -4.8), (11.6, -4.7), (12.6, -4.6), (13.6, -4.5)],
    [(0, 0), (0.8, -0.6), (1.6, -1.2), (2.5, -1.8), (3.3, -2.3), (4.1, -2.9), (4.9, -3.5), (5.8, -4.1), (6.7, -4.3),
     (7.7, -4.1), (8.7, -4), (9.7, -3.8), (10.7, -3.7), (11.7, -3.5), (12.7, -3.3), (13.7, -3)],
    [(0, 0), (0.8, -0.6), (1.7, -1.2), (2.5, -1.8), (3.3, -2.3), (4.2, -2.9), (5, -3.5), (5.8, -4.1), (6.8, -4), (7.8,
     -3.8), (8.8, -3.6), (9.8, -3.4), (10.8, -3.2), (11.8, -3), (12.8, -2.7), (13.8, -2.4)],
    [(0, 0), (0.9, -0.6), (1.7, -1.1), (2.6, -1.7), (3.4, -2.2), (4.3, -2.8), (5.1, -3.3), (6, -3.9), (6.9, -4), (8,
     -3.8), (9, -3.6), (10, -3.4), (11, -3.2), (11.9, -3), (12.9, -2.7), (13.9, -2.5)],
    [(0, 0), (0.8, -0.6), (1.6, -1.2), (2.4, -1.9), (3.2, -2.5), (3.9, -3.2), (4.8, -3.7), (5.7, -4.1), (6.7, -4.3),
     (7.7, -4.2), (8.7, -4), (9.7, -3.9), (10.7, -3.7), (11.7, -3.5), (12.7, -3.3), (13.7, -3)],
]
# the same drive, t = 46-57 s: in our own lane
NORMAL = [
    [(0, 0), (1, -0.1), (2, -0.1), (3, -0.2), (4, -0.3), (5.1, -0.3), (6.1, -0.4), (7.1, -0.3), (8.1, -0.3), (9.1,
     -0.2), (10.1, -0.2), (11.1, -0.2), (12.2, -0.2), (13.2, -0.1), (14.2, -0.1), (15.2, -0.2)],
    [(0, 0), (1, -0.1), (2, -0.2), (3.1, -0.3), (4.1, -0.4), (5.1, -0.5), (6.1, -0.6), (7.1, -0.7), (8.1, -0.7), (9.2,
     -0.8), (10.2, -0.7), (11.2, -0.7), (12.2, -0.7), (13.2, -0.8), (14.3, -0.7), (15.3, -0.7)],
    [(0, 0), (1, -0.1), (2, -0.2), (3, -0.4), (4, -0.5), (5, -0.6), (6, -0.7), (7.1, -0.8), (8.1, -0.8), (9.1, -0.8),
     (10.1, -0.7), (11.1, -0.7), (12.1, -0.7), (13.1, -0.7), (14.2, -0.6), (15.2, -0.6)],
    [(0, 0), (1, -0.1), (2, -0.2), (3, -0.3), (4.1, -0.4), (5.1, -0.5), (6.1, -0.6), (7.1, -0.6), (8.1, -0.6), (9.1,
     -0.5), (10.1, -0.5), (11.2, -0.4), (12.2, -0.4), (13.2, -0.4), (14.2, -0.3), (15.2, -0.3)],
    [(0, 0), (1, -0.2), (2, -0.3), (3.1, -0.5), (4.1, -0.7), (5.1, -0.9), (6.1, -1), (7.2, -1.2), (8.2, -1.1), (9.2,
     -1.2), (10.3, -1.3), (11.3, -1.3), (12.3, -1.3), (13.4, -1.4), (14.4, -1.4), (15.4, -1.4)],
    [(0, 0), (1, -0.2), (2, -0.4), (3, -0.6), (3.9, -0.8), (4.9, -0.9), (5.9, -1.1), (6.9, -1.3), (7.9, -1.3), (8.9,
     -1.4), (9.9, -1.4), (10.9, -1.5), (11.9, -1.6), (12.9, -1.6), (13.9, -1.7), (14.9, -1.7)],
    [(0, 0), (1, -0.1), (2.1, -0.3), (3.1, -0.4), (4.1, -0.5), (5.1, -0.7), (6.2, -0.8), (7.2, -0.8), (8.2, -0.8),
     (9.3, -0.8), (10.3, -0.8), (11.3, -0.7), (12.4, -0.6), (13.4, -0.5), (14.4, -0.4), (15.5, -0.2)],
    [(0, 0), (1, -0.1), (2, -0.2), (3, -0.4), (4, -0.5), (5.1, -0.6), (6.1, -0.7), (7.1, -0.7), (8.1, -0.6), (9.1,
     -0.6), (10.1, -0.5), (11.1, -0.4), (12.2, -0.2), (13.2, -0), (14.1, 0.2), (15.1, 0.6)],
]
# opbridge_20261219_122011, t = 38-40 s: in our own lane, in a right-hand bend
BEND = [
    [(0, 0), (1, -0.3), (2, -0.5), (3, -0.8), (4, -1), (5, -1.3), (5.9, -1.9), (6.7, -2.5), (7.5, -3.1), (8.2, -3.9),
     (8.9, -4.6), (9.6, -5.4), (10.2, -6.2), (10.8, -7.1), (11.4, -7.9), (11.9, -8.8)],
    [(0, 0), (1, -0.3), (1.9, -0.7), (2.9, -1), (3.8, -1.4), (4.8, -1.7), (5.7, -2.2), (6.5, -2.9), (7.3, -3.5), (8,
     -4.3), (8.7, -5), (9.3, -5.8), (10, -6.6), (10.5, -7.5), (11.1, -8.3), (11.6, -9.2)],
    [(0, 0), (0.9, -0.4), (1.9, -0.8), (2.8, -1.2), (3.7, -1.5), (4.6, -1.9), (5.5, -2.3), (6.3, -3), (7.1, -3.6),
     (7.8, -4.3), (8.5, -5.1), (9.1, -5.8), (9.8, -6.6), (10.4, -7.4), (10.9, -8.2), (11.5, -9.1)],
    [(0, 0), (1, -0.3), (1.9, -0.7), (2.9, -1), (3.8, -1.4), (4.7, -1.8), (5.6, -2.3), (6.4, -2.9), (7.2, -3.5), (8,
     -4.2), (8.7, -4.9), (9.4, -5.6), (10.1, -6.4), (10.8, -7.1), (11.4, -7.9), (12.1, -8.7)],
    [(0, 0), (1, -0.3), (1.9, -0.7), (2.9, -1), (3.9, -1.4), (4.8, -1.7), (5.7, -2.2), (6.6, -2.7), (7.5, -3.3), (8.3,
     -3.9), (9.1, -4.6), (9.9, -5.2), (10.6, -5.9), (11.3, -6.7), (12, -7.4), (12.7, -8.2)],
]


# Whole approaches, read again every 0.7 s: (speed km/h, shift m, strip that is not road m)
# opbridge_20261219_122705 from t = 57.5 s: open junction, then the median starts at t = 63 s
JUNCTION = [(43, -1.9, 0.0), (45, -2.5, 0.2), (40, -3.5, 0.2), (38, -4.1, 0.2), (30, -4.4, 0.2), (24, -4.9, 0.2), (22, -5.2, 0.0),
            (27, -5.3, 0.4), (29, -5.5, 2.0), (24, -5.5, 1.8), (19, -5.5, 2.0)]
# opbridge_20261219_124634 from t = 10.1 s: median in between all the way; subtitles over the minimap up to t = 14.3 s
MEDIAN = [(12, -7.2, 2.8), (19, -1.0, 1.4), (21, -4.4, 2.0), (17, -0.7, 1.0), (23, -0.7, 1.0), (25, None, 2.0), (30, -0.6, 0.4),
          (35, -6.4, 2.0), (44, -6.9, 2.0), (47, -7.3, 1.8), (48, -7.2, 2.0)]


def _drive(samples, step=0.7):
    rule = RouteSide()
    return [(rule.update(100.0 + i * step, 100.0 + i * step, y, w, v / 3.6, True), rule.wrong) for i, (v, y, w) in enumerate(samples)]


def _run(lines, holding=True, v=7.0, step=0.5, strip=0.0):
    rule = RouteSide()
    return [i for i, p in enumerate(lines) if rule.update(100.0 + i * step, 100.0 + i * step, route_shift(p), strip, v, holding)]


@pytest.mark.parametrize("lines", [NORMAL, BEND, BEND * 4])
def test_our_own_lane_never_hands_over(lines):
    assert _run(lines) == []


def test_oncoming_lanes_hand_over_within_two_seconds():
    assert _run(NORMAL + ONCOMING)[0] <= len(NORMAL) + 3


def test_the_junction_hands_over_before_the_median_starts():
    assert [go for go, _ in _drive(JUNCTION)].index(True) <= 5


def test_a_median_in_between_means_slow_down_not_steer_across():
    out = _drive(MEDIAN)
    assert not any(go for go, _ in out)
    assert out[-1][1]


def test_after_the_median_the_next_gap_is_used():
    assert _drive(MEDIAN + [(25, -7.0, 2.0), (25, -7.0, 0.4)])[-1][0]


def test_one_wild_reading_or_an_unreadable_line_is_not_enough():
    assert _run([NORMAL[0], ONCOMING[2], NORMAL[0], ONCOMING[2], ONCOMING[2], None, ONCOMING[2], ONCOMING[2], NORMAL[0]]) == []


def test_only_the_right_side_counts():
    assert _run([[(x, -y) for x, y in p] for p in ONCOMING] * 3) == []


def test_only_while_openpilot_drives_and_not_at_speed():
    assert _run(ONCOMING, holding=False) == []
    assert _run(ONCOMING, v=15.0) == []


def test_the_same_reading_is_counted_once():
    rule = RouteSide()
    assert not any(rule.update(100.0 + i * 0.01, 100.0, -5.0, 0.0, 7.0, True) for i in range(200))


def test_a_gap_in_the_readings_starts_over():
    rule = RouteSide()
    assert not any(rule.update(t, t, -5.0, 0.0, 7.0, True) for t in (100.0, 100.5, 103.0, 103.5))


def test_the_warning_ends():
    rule = RouteSide()
    for i in range(6):
        rule.update(100.0 + i * 0.5, 100.0 + i * 0.5, -5.0, 2.0, 7.0, True)
    assert rule.wrong
    rule.update(103.0, 102.5, None, None, 7.0, True)
    assert rule.wrong  # nothing new read yet
    rule.update(107.0, 102.5, None, None, 7.0, True)
    assert not rule.wrong


def test_no_line_no_shift():
    assert route_shift(None) is None
    assert route_shift(ONCOMING[0][:5]) is None


@pytest.mark.parametrize("road, median", [((20, 10, 125), (110, 12, 106)), ((118, 45, 84), (120, 120, 45)), ((20, 10, 125), (50, 90, 120))])
def test_strip_between_finds_a_median(road, median):
    """Town by day (gray on gray), night (navy), grass."""
    mm = MinimapRoute(MinimapConfig.load(Path(__file__).parents[1] / "configs/minimap_gta6.json"))
    mm.process(np.full((1080, 1920, 3), 125, np.uint8))
    mm.last_hsv[:] = road
    line = np.array([[0.0, 0.0]] + [[x, -6.0] for x in np.arange(3.0, 20.0)])
    assert mm.strip_between(line) == 0.0
    for x in np.arange(1.0, 12.0, 0.05):
        for y in np.arange(-4.0, -2.0, 0.05):
            u, v = np.round(mm.ego_to_px(np.array([[x, y]]))[0]).astype(int)
            mm.last_hsv[v, u] = median
    assert 1.4 <= mm.strip_between(line) <= 2.6
    assert mm.strip_between(line * [1.0, -1.0]) == 0.0


# 2026-12-20: (speed km/h, shift m, strip m, yellow line on our left) every 0.1 s up to the hit
D43 = ([(52, -2.3, 0.0, 0)] * 4 + [(52, -2.5, 0.0, 0)] * 5 + [(52, -2.8, 0.4, 0)] * 5 + [(48, -3.3, 0.0, 0)] * 4 + [(45, -3.3, 0.0, 1)]
       + [(42, -3.5, 0.2, 1)] * 5 + [(39, -3.6, 0.2, 1)] * 6 + [(39, -3.8, 0.0, 1)] * 4)  # wide motorway, the line three lanes over
D38 = [(33, -2.9, 0.0, 1)] * 6 + [(34, -3.1, 0.0, 1)] * 11 + [(30, -3.4, 0.0, 1)] * 6 + [(29, -3.9, 0.0, 1)] * 4
D26 = [(30, -6.2, 0.0, 0)] * 6 + [(33, -5.5, 0.0, 0)] * 8 + [(36, -5.1, 0.0, 0)] * 6 + [(39, -5.0, 0.0, 0)] * 4  # really in the oncoming lanes


def _read(samples, yellow=True):
    """The line is read about every 0.6 s, the yellow lines all the time."""
    rule, read_t, last, out = RouteSide(), 0.0, None, []
    for i, (v, y, w, left) in enumerate(samples):
        t = 100.0 + 0.1 * i
        read_t, last = (t, y) if y != last or t - read_t > 0.6 else (read_t, last)
        out.append(rule.update(t, read_t, y, w, v / 3.6, True, bool(left) and yellow) or rule.wrong)
    return any(out)


@pytest.mark.parametrize("drive", [D43, D38])
def test_our_own_carriageway_with_the_yellow_line_on_the_left(drive):
    assert _read(drive, yellow=False)  # the hit as it was
    assert not _read(drive)


def test_a_few_yellow_readings_do_not_hide_the_oncoming_lanes():
    assert _read(D26)
    assert _read([(*q[:3], int(i % 3 == 0)) for i, q in enumerate(D26)])  # a guard rail in orange lamp light now and then
