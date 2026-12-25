"""Low-fuel light and empty tank (opbridge/fuel.py); 2026-12-19, D39."""
import cv2
import numpy as np
import pytest

from opbridge.fuel import ICON, FuelLight, red_pump


def _hud(icon=ICON[0], value=200, behind=(40, 60, 50), size=(1920, 1080)):
    im = np.full((1080, 1920, 3), behind, np.uint8)
    if icon:
        x, y = icon
        c = cv2.cvtColor(np.uint8([[[174, 190, value]]]), cv2.COLOR_HSV2BGR)[0, 0].tolist()
        cv2.rectangle(im, (x - 5, y - 6), (x + 4, y + 6), c, -1)
    return cv2.resize(im, size)


@pytest.mark.parametrize("icon", ICON)
@pytest.mark.parametrize("value", [110, 230])  # it pulses
def test_red_pump_is_seen_in_both_places(icon, value):
    assert red_pump(_hud(icon, value)) > 0.3


def test_no_red_pump():
    assert red_pump(_hud(None)) == 0.0
    assert red_pump(_hud(None, behind=(40, 30, 190))) <= 0.0  # a red car behind the HUD
    assert red_pump(_hud(size=(1280, 720))) > 0.3


def _light(reds, step=0.5):
    f = FuelLight()
    return f, [f.see(100.0 + i * step, r) for i, r in enumerate(reds)]


def test_light_is_judged_over_several_pictures():
    f, new = _light([0.5] * 10)
    assert f.low and new.index(True) == 5 and sum(new) == 1
    assert not _light([0.5, 0.0, 0.0] * 6)[0].low
    f, _ = _light([0.5] * 20 + [0.0] * 20)
    assert not f.low


def _push(f, phases, v=0.0):
    t, out = 0.0, []
    for s, thr, rev in phases:
        for _ in range(int(s / 0.05)):
            t += 0.05
            out.append(f.push(t, v, thr, rev))
    return out


def test_empty_needs_the_light_and_no_movement_either_way():
    f, _ = _light([0.5] * 10)
    assert sum(_push(f, [(3.5, 0.5, 0.0), (1.5, 0.0, 0.6)])) == 1 and f.empty
    for low, phases, v in ((False, [(4, .5, 0), (2, 0, .6)], 0.0), (True, [(9, .5, 0)], 0.0), (True, [(9, 0, .6)], 0.0),
                           (True, [(4, .5, 0), (2, 0, .6)], 1.0), (True, [(60, 0, 0)], 0.0)):
        f = FuelLight(low=low)
        assert not any(_push(f, phases, v)) and not f.empty


def test_refuelled_or_moving_again():
    f = FuelLight(low=True, empty=True)
    f.push(0.0, 3.0, 0.5, 0.0)
    assert not f.empty
    f, _ = _light([0.5] * 10)
    f.empty = True
    for i in range(30):
        f.see(105.0 + i * 0.5, 0.0)
    assert not f.low and not f.empty
