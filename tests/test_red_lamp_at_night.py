"""Far red warning lamps at night are not traffic lights (opbridge/redlight.py: lamps)."""
import numpy as np
import pytest

from opbridge.redlight import lamps

RED = (45, 40, 215)


def _picture(sky, at, size, width=1920):
    s = width / 1920
    img = np.full((int(1080 * s), width, 3), sky, np.uint8)
    (x, y), (w, h) = at, size
    img[round(y * s):round((y + h) * s), round(x * s):round((x + w) * s)] = RED
    return img


@pytest.mark.parametrize("sky, size, found", [
    ((14, 12, 10), (5, 5), False),  # D84: tower lamps
    ((14, 12, 10), (10, 10), True),  # the real lights at night: 8-30 px
    ((150, 140, 135), (5, 5), True),  # by day the lamp does not glow
    ((150, 140, 135), (10, 8), True),
])
def test_small_lamps_count_by_day_only(sky, size, found):
    assert bool(lamps(_picture(sky, (1100, 290), size))) is found


def test_the_health_bar_is_not_a_light():
    assert not lamps(_picture((150, 140, 135), (46, 36), (14, 10)))
    assert lamps(_picture((150, 140, 135), (46, 136), (14, 10)))


def test_the_sizes_follow_the_picture_width():
    assert lamps(_picture((14, 12, 10), (1100, 290), (10, 10), width=1280))
    assert not lamps(_picture((14, 12, 10), (1100, 290), (5, 5), width=1280))
