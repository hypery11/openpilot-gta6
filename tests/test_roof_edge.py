"""Top edge of our own car, measured from what stays still while the road moves (2026-12-26).

A fixed margin of 0.03 above the YOLO box hid 3-4 m of real road in front of a small car (lane position error 11.9 instead of
6.7 cm), and a smaller one shows the roof lights of a pickup, which the hole filling smears down the road as rows of dots."""
import numpy as np

from opbridge.egocar import EgoCarFinder, RoofEdge

BOX = (0.41, 0.53, 0.59, 0.83)


def _pictures(n, roof_lights=False, lead=False, line=False, seed=1):
    """Moving road texture with a still car drawn on it (luma, 1920x1080)."""
    rng = np.random.default_rng(seed)
    road = np.kron(rng.integers(70, 110, (270, 480)), np.ones((8, 8))).astype(np.uint8)
    for k in range(n):
        y = np.roll(road, 37 * k, 0)[:1080, :1920].copy()
        y = np.pad(y, ((0, 1080 - y.shape[0]), (0, 1920 - y.shape[1])), mode="wrap") if y.shape != (1080, 1920) else y
        y[int(0.53 * 1080):int(0.83 * 1080), int(0.41 * 1920):int(0.59 * 1920)] = 30
        y[640:700, 860:1060] = 180
        if roof_lights:
            for cx in (920, 960, 1000):
                y[552:576, cx - 12:cx + 12] = 20
        if line:  # a solid lane line next to a car that keeps its place in the lane: it stands still too
            for v in range(400, 1080):
                u = int(955 + 0.75 * (v - 440))
                if not (v >= 0.53 * 1080 and u < 0.59 * 1920):
                    y[v, u - 5:u + 6] = 235
        if lead:  # a car ahead at a constant distance
            y[440:500, 930:990] = 220
        yield y


def _measure(**kw):
    r = RoofEdge()
    for y in _pictures(30, **kw):
        r.add(y, BOX)
    return r.top


def test_small_car_roof_is_where_the_box_says():
    assert abs(_measure() - 0.53) < 0.004


def test_roof_lights_are_part_of_the_car():
    assert abs(_measure(roof_lights=True) - 552 / 1080) < 0.004


def test_a_car_ahead_at_a_constant_distance_is_not():
    assert abs(_measure(lead=True) - 0.53) < 0.004


def test_a_solid_line_beside_the_car_is_not():
    """20261225_183408: 35 s with the white line in the same place, measured 65 px above the roof."""
    assert abs(_measure(line=True) - 0.53) < 0.004
    assert abs(_measure(line=True, roof_lights=True) - 552 / 1080) < 0.004


def test_one_wrong_measurement_changes_nothing():
    r = RoofEdge()
    for t in (0.528, 0.527, 0.468, 0.529, 0.528):
        r.note(t)
    assert abs(r.top - 0.528) < 0.002


def test_unknown_until_measured_and_after_a_car_change():
    r = RoofEdge()
    for y in _pictures(8):
        r.add(y, BOX)
    assert r.top is None
    for y in _pictures(30):
        r.add(y, BOX)
    assert r.top is not None
    r.reset()
    assert r.top is None


def test_dark_picture_without_any_edge_is_unknown():
    r = RoofEdge()
    for _ in range(30):
        r.add(np.full((1080, 1920), 17, np.uint8), BOX)
    assert r.top is None


def test_mask_uses_the_measured_roof():
    f = EgoCarFinder()
    for k in range(8):
        f.add(0.5 * k, BOX)
    c = f.cfg
    assert abs(f.estimate(4.0)[1] - (0.53 - c.margin_top)) < 1e-6 and abs(f.margin_top - c.margin_top) < 1e-6  # not measured yet
    f.roof.top = 0.512  # roof lights
    assert abs(f.estimate(4.0)[1] - (0.512 - c.roof_margin)) < 1e-6
    assert abs(f.margin_top - (0.53 - 0.512 + c.roof_margin)) < 1e-6  # box top = mask top + this
    c.roof = False  # switched off while driving: the fixed margin again
    assert abs(f.estimate(4.0)[1] - (0.53 - c.margin_top)) < 1e-6 and abs(f.margin_top - c.margin_top) < 1e-6
    f.reset()
    assert f.roof.top is None
