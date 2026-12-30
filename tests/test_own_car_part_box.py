"""Our own car does not shrink. 2026-12-19, D30 (dark pickup at night): YOLO saw only the cab, the measured box shrank to it for 68 s,
the uncovered tailgate stayed in openpilot's picture and the emergency brake hit for our own roof."""
import pytest

from opbridge.egocar import EgoCarFinder

WHOLE = (0.420, 0.538, 0.580, 0.865)
CAB = (0.440, 0.542, 0.558, 0.708)
TAILGATE = (0.421, 0.685, 0.579, 0.872)


def drive(finder, boxes, t=0.0):
    for b in boxes:
        t += 0.5
        finder.add(t, b)
    return t


@pytest.mark.parametrize("part", [CAB, TAILGATE])
def test_a_part_of_the_car_does_not_replace_the_whole(part):
    f = EgoCarFinder(detector=object())
    before = f.estimate(drive(f, [WHOLE] * 12))
    t = drive(f, [part] * 20, 6.0)
    assert f.estimate(t) in (None, before)  # None: nothing new, the old box stays in use
    assert f.estimate(drive(f, [WHOLE] * 6, t)) == before


def test_zoom_with_speed_is_followed():
    f = EgoCarFinder(detector=object())
    t = drive(f, [(0.391, 0.517, 0.609, 0.934)] * 12)
    far = (0.428, 0.526, 0.574, 0.830)  # 73 % as high
    assert f.estimate(drive(f, [far] * 14, t))[3] == pytest.approx(far[3] + f.cfg.margin_bottom)


def test_first_seen_in_part_waits_for_the_whole():
    f = EgoCarFinder(detector=object())
    t = drive(f, [CAB] * 8)
    assert f.estimate(t) is None  # up to 0.7.1 the cab was the car until then (2026-12-30, D415: collision)
    assert f.estimate(drive(f, [WHOLE] * 12, t))[3] > 0.87


def test_a_smaller_car_is_measured_after_a_change():
    small = (0.440, 0.660, 0.560, 0.850)
    f = EgoCarFinder(detector=object())
    t = drive(f, [WHOLE] * 12)
    f.estimate(t)
    f.reset()  # back in a vehicle
    assert f.estimate(drive(f, [(0.430, 0.605, 0.570, 0.850)] * 6, t))[1] > 0.55  # as low as whole cars get in 501 recorded drives
    g = EgoCarFinder(detector=object())  # change not noticed: after part_max_n boxes
    t = drive(g, [WHOLE] * 12)
    g.estimate(t)
    assert g.estimate(drive(g, [small] * (g.cfg.part_max_n + 12), t))[1] > 0.6
