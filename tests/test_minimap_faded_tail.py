"""The GPS line fades out towards the arrow, and the faded piece has the colour of grass. Right before a corner that looked like "the route
is on another road": a detour along the roads was put in front of the line (2026-12-20, D66: the car steered left for 2 s in a right turn,
then to full lock and onto the sidewalk). Drawn maps only."""
import numpy as np
import pytest

from test_minimap_connector import ARROW, CYAN, GRASS, ROAD, canvas, run


def corner(side: int, gap_px: int) -> np.ndarray:
    """Our road, a crossing road ahead; the line starts gap_px ahead of the arrow and bends off at once (side +1 = right)."""
    img = canvas()
    top = ARROW[1] - gap_px
    img[top - 16:top + 14] = ROAD  # crossing road, the arrow stands at its edge
    img[top:ARROW[1] - 4, 146:155] = GRASS  # the faded piece
    img[top - 8:top, 147:154] = CYAN
    if side > 0:
        img[top - 8:top - 1, 147:] = CYAN
    else:
        img[top - 8:top - 1, :154] = CYAN
    return img


@pytest.mark.parametrize("side", [1, -1])
@pytest.mark.parametrize("gap_px", [14, 16, 20])
def test_faded_tail_before_a_corner_is_no_other_road(side, gap_px):
    res = run(corner(side, gap_px))
    assert res.found and res.connector_xy is None
    near = res.route_xy[res.route_xy[:, 0] < 0.7 * gap_px * 0.25]
    assert np.abs(near[:, 1]).max() < 0.6  # straight ahead first
    assert res.route_xy[-1][1] * side < -10.0  # then off to the side of the turn


def test_a_line_that_starts_beside_us_still_gets_the_detour():
    img = canvas()
    img[:, 170:201] = ROAD  # parallel road behind a 1 m strip of grass
    img[70:91, 135:201] = ROAD
    img[0:148, 182:189] = CYAN
    res = run(img)
    assert res.connector_xy is not None or not res.found
