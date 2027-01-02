"""AEB leaves a car that openpilot follows to openpilot (opbridge/aeb.py: Aeb.room, Aeb.closing; 2026-12-20, D43)."""
import pytest

from opbridge.aeb import Aeb, Obstacle

# opbridge_20261220_013211: (seconds, speed km/h, our gap m, openpilot's lead: distance m, speed m/s, probability)
CUT_IN = [(0.0, 64, 9.4, 10.28, 17.9, 0.993), (0.2, 64, 9.65, 9.08, 17.83, 0.991), (0.5, 64, 10.34, 10.28, 18.0, 0.979),
          (0.7, 64, 11.13, 10.27, 17.95, 0.985), (1.0, 64, 13.08, 12.3, 17.38, 0.978)]
TRAFFIC = [(0.0, 60, 21.3, 20.23, 17.27, 0.974), (0.2, 58, 21.43, 17.55, 17.52, 0.998), (0.4, 56, 22.17, 18.85, 17.84, 0.999),
           (0.6, 57, 23.06, 22.73, 16.85, 0.999), (0.9, 54, 25.21, 22.99, 17.19, 0.999)]


def _modes(rows, lead=True, name="car", prob=None, width=lambda gap: 1800.0 / gap):
    aeb, out = Aeb(), []
    for t, kph, gap, d, vl, p in rows:
        w = width(gap) / 1920  # fractions of the picture, as obstacles() gives them
        aeb.observe(t, [Obstacle(name, 0.9, gap, 0.5, "ground", (0.5 - w / 2, 0.46, 0.5 + w / 2, 0.56))])
        out.append(aeb.update(t, kph / 3.6, d, *((vl, p if prob is None else prob) if lead else ())))
    return out


@pytest.mark.parametrize("rows", [CUT_IN, TRAFFIC])
def test_no_full_brake_for_a_car_as_fast_as_we_are(rows):
    assert "brake" in _modes(rows, lead=False)  # as it was
    assert "brake" not in _modes(rows)


def test_normal_following_is_left_alone_but_a_close_car_still_cuts_the_throttle():
    assert _modes(TRAFFIC)[0] == ""  # 21 m at 60 km/h
    assert _modes(CUT_IN)[0] == "cut"  # 9 m at 64 km/h


@pytest.mark.parametrize("lead_v", [0.0, 5.0])
def test_a_much_slower_car_is_braked_for_as_before(lead_v):
    rows = [(0.1 * i, 60, 26.0 - 0.1 * i * (16.7 - lead_v), 26.0 - 0.1 * i * (16.7 - lead_v), lead_v, 0.99) for i in range(6)]
    assert _modes(rows) == _modes(rows, lead=False)
    assert "brake" in _modes(rows)


def test_a_somewhat_slower_car_is_braked_for_while_there_is_room():
    gaps = [40.0 - 0.1 * i * 6.7 for i in range(50)]  # 60 km/h behind a car at 36 km/h, never slowing down
    modes = _modes([(0.1 * i, 60, g, g, 10.0, 0.99) for i, g in enumerate(gaps)])
    first = gaps[modes.index("brake")]
    assert 6.7 ** 2 / (2 * (first - 4.0)) < 2.5  # m/s² needed to be as slow as that car 4 m behind it


def test_openpilot_must_be_sure_and_mean_the_same_car():
    assert "brake" in _modes(TRAFFIC, prob=0.45)
    assert "brake" in _modes([(t, v, g, 1.2 * g if i else g, vl, 0.45) for i, (t, v, g, _, vl, _) in enumerate(TRAFFIC)])
    far = [(t, v, g, g + 30.0, vl, p) for t, v, g, _, vl, p in CUT_IN]  # openpilot follows another car farther ahead
    assert _modes(far) == _modes(far, lead=False)


def test_a_box_that_grows_fast_overrules_openpilot():
    """openpilot still thinks the car drives on, but it fills more and more of the picture."""
    rows = [(0.1 * i, 60, 22.0 - i, 22.0 - i, 16.5, 0.99) for i in range(8)]
    assert "brake" in _modes(rows)


def test_only_cars_and_only_at_speed():
    assert "brake" in _modes(TRAFFIC, name="person")
    slow = [(0.1 * i, 20, 3.5, 3.5, 5.5, 0.99) for i in range(5)]
    assert _modes(slow) == _modes(slow, lead=False)


# opbridge_20261223_014313 (D141): a pickup with a trailer braking ahead, openpilot's lead at prob 0.82-0.94
BRAKING_PICKUP = [(0.0, 49, 20.78, 21.4, 10.37, 0.867), (0.1, 49, 19.22, 20.9, 7.11, 0.815), (0.2, 49, 17.21, 18.05, 5.94, 0.836),
                  (0.3, 50, 15.89, 16.51, 5.94, 0.92), (0.45, 50, 13.12, 16.41, 5.54, 0.941)]


def test_a_car_as_fast_as_we_are_needs_less_certainty():
    """2026-12-24 D269/D199: false full brakes for leads openpilot saw at prob 0.52-0.57 that were not closing in."""
    assert "brake" not in _modes(TRAFFIC, prob=0.57)
    assert "brake" not in _modes(CUT_IN, prob=0.57)


def test_a_braking_car_still_needs_a_sure_openpilot():
    """A plain lower prob would have braked 0.15 s later for D141 (replay: gap 2.4 -> 1.8 m)."""
    assert _modes(BRAKING_PICKUP)[0] == "brake"
    assert _modes(BRAKING_PICKUP) == _modes(BRAKING_PICKUP, lead=False)


# opbridge_20261225_035721 (D329): a car that had just overtaken us cut in 25 m ahead; openpilot read it 1.3-1.6 m/s slower
CUT_IN_READ_SLOWER = [(0.0, 57, 24.69, 25.38, 14.6, 0.708), (0.05, 57, 24.69, 25.65, 14.25, 0.639),
                      (0.15, 55, 25.4, 25.94, 14.57, 0.569), (0.2, 54, 26.5, 32.79, 14.59, 0.535)]


def test_a_cut_in_read_a_little_slower_is_not_braked_for():
    """2026-12-25 D329: full brake 57 -> 47 km/h for nothing (also 12-24 18:50, a box truck at 15 m read 1.4 m/s slower)."""
    assert "brake" in _modes(CUT_IN_READ_SLOWER, lead=False)
    assert "brake" not in _modes(CUT_IN_READ_SLOWER)


# opbridge_20270102_081902 (D438): a motorcyclist ahead at 34 km/h, openpilot's lead probability 0.00-0.09. Seconds, gap m, box left and right
RIDER = [(0.0, 27.6, 0.481, 0.498), (0.1, 26.3, 0.482, 0.499), (0.2, 25.1, 0.482, 0.499), (0.3, 23.9, 0.483, 0.501), (0.4, 22.5, 0.484, 0.501),
         (0.5, 20.9, 0.485, 0.502), (0.6, 19.6, 0.484, 0.503), (0.7, 18.6, 0.485, 0.504), (0.8, 17.2, 0.485, 0.504), (0.9, 16.0, 0.485, 0.505),
         (1.0, 14.4, 0.481, 0.507), (1.1, 13.8, 0.481, 0.507)]


def _ride(rows, kph=34, name="motorcycle"):
    aeb, out = Aeb(), []
    for t, gap, x0, x1 in rows:
        aeb.observe(t, [Obstacle(name, 0.5, gap, -0.3, "ground", (x0, 0.50, x1, 0.535))])
        out.append(aeb.update(t, kph / 3.6))
    return out


def test_something_growing_fast_ahead_needs_no_second_witness():
    """2027-01-02 (D438): only the throttle was cut, because above 29 km/h a full brake needed openpilot's own lead. We ran into the rider."""
    modes = _ride(RIDER)
    assert modes[-2:] == ["brake", "brake"] and "brake" not in modes[:-2]


def test_what_does_not_grow_still_needs_it():
    """72 km/h in a curve, 2026-11-20: a car in the next lane, 14 m away for a while."""
    assert set(_ride([(t, 14.0, 0.481, 0.507) for t, *_ in RIDER])) == {"cut"}
    assert set(_ride(RIDER[-2:])) == {"cut"}, "seen for 0.1 s only"
