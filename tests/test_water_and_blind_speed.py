"""D11 (opbridge_20261219_132146): a false "stuck" while there was no speed reading, then a drive into the river."""
import cv2
import numpy as np
import pytest

from opgta6.control.recovery import StuckRecovery
from opgta6.vision.minimap import MinimapConfig, MinimapRoute

ROAD, GRASS, HOUSE, LINE = (115, 40, 82), (90, 150, 45), (113, 95, 80), (87, 170, 230)
NIGHT_WATER, DAY_WATER = (120, 95, 70), (94, 100, 145)


def _map(ground, ahead=None, strip=None):
    """Minimap with one colour everywhere, optionally another one from 5 m ahead of the car on and a 6 m wide strip along the way."""
    m = MinimapRoute(MinimapConfig.load("configs/minimap_gta6.json"))
    m.process(np.zeros((1080, 1920, 3), np.uint8))
    hsv = np.empty_like(m.last_hsv)
    hsv[:] = ground
    if ahead is not None:
        hsv[: int(m.ego_to_px(np.array([[5.0, 0.0]]))[0, 1])] = ahead
    if strip is not None:
        for x in np.arange(-3.0, 40.0, 0.1):
            (u0, v), (u1, _) = m.ego_to_px(np.array([[x, 3.0], [x, -3.0]]))
            if 0 <= v < len(hsv):
                hsv[int(v), max(0, int(u0)) : int(u1) + 1] = strip
    m.last_hsv = hsv
    return m


AHEAD = np.stack([np.linspace(0.0, 15.0, 15), np.zeros(15)], axis=1)


@pytest.mark.parametrize("water", [NIGHT_WATER, DAY_WATER])
def test_no_way_through_water(water):
    assert _map(GRASS, ahead=water).over_water(AHEAD)
    assert not _map(GRASS, ahead=water, strip=ROAD).over_water(AHEAD)  # a bridge
    assert not _map(water, strip=LINE).over_water(AHEAD)  # the GPS line on a bridge


@pytest.mark.parametrize("ground", [ROAD, GRASS, HOUSE, LINE])
def test_dry_ground(ground):
    assert not _map(ground).over_water(AHEAD)


def _push(rec, seconds, fresh, t=0.0):
    """Time at which the recovery starts with the throttle pressed and the speed value at 0.13 m/s, or None."""
    for _ in range(int(seconds / 0.05)):
        t += 0.05
        if rec.update(t, engaged=True, throttle_cmd=0.26, v_est=0.13, k_target=0.0, v_fresh=fresh) is not None:
            return t
    return None


def test_no_speed_reading_is_not_being_stuck():
    assert _push(StuckRecovery(), 4.0, fresh=False) is None
    assert _push(StuckRecovery(), 4.0, fresh=True) is not None


def test_time_without_a_reading_does_not_count_later():
    rec = StuckRecovery()
    assert _push(rec, 1.0, fresh=True) is None
    assert _push(rec, 1.4, fresh=False, t=1.0) is None
    assert _push(rec, 0.3, fresh=True, t=2.4) is None
    assert _push(rec, 3.0, fresh=True, t=2.7) is not None


def test_recovers_in_the_end_without_any_reading():
    t = _push(StuckRecovery(), 12.0, fresh=False)
    assert t is not None and t > 6.0


def _two_lines(start_m, back_m, prefer_start=True):
    """GPS line starting 3 m ahead and start_m to the left of the car; its way back passes back_m to the left, from border to border."""
    m = MinimapRoute(MinimapConfig.load("configs/minimap_gta6.json"))
    m.cfg.prefer_start = prefer_start
    img = np.full((1080, 1920, 3), (84, 72, 70), np.uint8)
    m.process(img)
    x0, y0, _, _ = m.roi_px
    for left, first in ((start_m, 3.0), (back_m, -6.0)):
        px = m.ego_to_px(np.stack([np.arange(first, 60.0, 0.5), np.full(int((60.0 - first) / 0.5), left)], axis=1)) / m.scale + (x0, y0)
        cv2.polylines(img, [np.round(px).astype(np.int32)], False, (230, 222, 77), 15)
    return m.process(img)


@pytest.mark.parametrize("start_m,back_m", [(-5.0, 1.5), (-3.0, 5.0)])
def test_follows_the_line_that_starts_at_the_car(start_m, back_m):
    r = _two_lines(start_m, back_m)
    assert r.found
    far = r.route_xy[r.route_xy[:, 0] > 6.0]
    assert len(far) > 5 and np.abs(far[:, 1] - start_m).max() < 1.5


def test_without_the_rule_it_followed_the_way_back():
    r = _two_lines(-5.0, 1.5, prefer_start=False)
    assert r.found and r.route_xy[:, 1].max() > 0.5  # first to the left, towards the way back
    assert _two_lines(-5.0, 1.5).route_xy[:, 1].max() < 0.2
