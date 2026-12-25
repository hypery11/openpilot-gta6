"""The GPS line fades out over the last metres before our arrow. The faint piece used to be replaced by a straight line from the car to the
first bright pixels: before a corner those already lie in the bend, so the car drove towards the inside of the corner from 15-25 m on and its
right wheels went over the kerb (2026-12-20, D66-D68: five right turns of eight). Drawn maps only."""
import numpy as np
import pytest

from opbridge.turnassist import pursuit, real_path
from opgta6.vision.minimap import MinimapRoute
from test_minimap_connector import ARROW, CYAN, GRASS, ROAD, canvas, cfg, run

NIGHT_ROAD, NIGHT_BLOCK = (76, 66, 67), (33, 17, 15)


def draw(side: int, car_off: int = 0, fade_px: int = 30, bend_px: int = 34, road=ROAD, block=GRASS, tail: bool = True) -> np.ndarray:
    """A corner bend_px ahead; the line lies car_off px to the left of the arrow and fades out over fade_px towards it."""
    img = canvas()
    img[:] = block
    img[:, 130:171] = road
    top, cx = ARROW[1] - bend_px, ARROW[0] - car_off
    img[top - 14:top + 14] = road
    cols = (cx - 3, 300) if side > 0 else (0, cx + 4)
    img[top - 3:top + 4, cols[0]:cols[1]] = CYAN
    for y in range(top + 4, ARROW[1] - 5):
        a = np.clip((ARROW[1] - 5 - y) / fade_px, 0.0, 1.0) if tail else float(y < top + 5)
        img[y, cx - 3:cx + 4] = np.round(a * np.array(CYAN) + (1 - a) * np.array(road)).astype(np.uint8)
    return img


@pytest.mark.parametrize("road,block", [(ROAD, GRASS), (NIGHT_ROAD, NIGHT_BLOCK)])
@pytest.mark.parametrize("side", [1, -1])
@pytest.mark.parametrize("car_off", [0, 4, -4])
def test_the_faint_piece_is_read_where_it_is(side, car_off, road, block):
    res = run(draw(side, car_off, road=road, block=block))
    assert res.found and res.connector_xy is None
    r = res.route_xy
    i = int(np.argmax(r[:, 0]))  # 0.25 m per pixel: the bend begins 8.5 m ahead
    y = np.interp([3.0, 4.0, 5.0, 6.0], r[: i + 1, 0], r[: i + 1, 1])
    assert np.abs(y - 0.25 * car_off).max() < 0.45
    assert r[-1][1] * side < -10.0


def test_without_a_faint_piece_nothing_is_invented():
    a, b = run(draw(1, tail=False)), run(draw(1))
    assert a.found and b.found
    assert a.start_gap_m > 5.0 > b.start_gap_m


def test_something_teal_beside_the_road_is_not_followed():
    img = draw(1, tail=False)
    img[118:146, 176:200] = (120, 130, 95)  # a large bluish block to the right of our road
    res = run(img)
    r = res.route_xy
    i = int(np.argmax(r[:, 0]))
    assert np.abs(np.interp([1.0, 2.0, 3.0, 4.0, 5.0], r[: i + 1, 0], r[: i + 1, 1])).max() < 1.0


def test_path_in_real_metres_keeps_its_first_metres():
    x = np.arange(0.0, 13.0)
    route = np.vstack([np.stack([x, 0 * x], axis=1), np.stack([0 * x[1:] + 12.0, -x[1:]], axis=1)])
    p = real_path(route, 0.6, 2.75)
    assert p[0, 0] < 3.5  # not 2.5 map metres = 7 m
    assert np.hypot(*np.diff(p, axis=0).T).max() < 1.1  # points close enough for a look-ahead of 3.5-5.5 m
    assert abs(np.interp(15.0, p[:20, 0], p[:20, 1]) - 0.6) < 0.05
    q = real_path(route, 0.0, 2.75)
    assert q[0, 0] == 0.0 and abs(q[:, 0].max() - 33.0) < 0.1


def beside(right_px: int, bright_px: int) -> np.ndarray:
    """A straight line right_px to the right of the arrow; bright from bright_px ahead on, fading out until level with the arrow."""
    img = canvas()
    img[:, 100:201] = ROAD
    cx, top = ARROW[0] + right_px, ARROW[1] - bright_px
    img[0:top, cx - 3:cx + 4] = CYAN
    for y in range(top, ARROW[1] - 2):
        a = (ARROW[1] - 2 - y) / bright_px
        img[y, cx - 3:cx + 4] = np.round(a * np.array(CYAN) + (1 - a) * np.array(ROAD)).astype(np.uint8)
    return img


def unfaded():
    c = cfg()
    c.fade_min = 0.0
    return MinimapRoute(c)


def first_step_deg(route) -> float:
    return float(np.degrees(np.arctan2(-route[1][1], route[1][0])))


@pytest.mark.parametrize("right_px,bright_px", [(20, 24), (26, 24), (20, 16), (30, 24)])
def test_a_line_in_another_lane_is_not_joined_at_a_right_angle(right_px, bright_px):
    """The car is lanes beside the line (bright from 35-46 deg to the right, the faint end at up to 80 deg): reading the faint piece must
    not make the way there steeper than without it."""
    img = beside(right_px, bright_px)
    new, old = first_step_deg(run(img).route_xy), first_step_deg(unfaded().process(img).route_xy)
    assert 15.0 < new < old + 1.0


def slanting(deg: float, ahead_px: int = 8, fade_px: int = 40) -> np.ndarray:
    """A line from a point just ahead of the arrow, running off deg to the left, fading out towards that point."""
    img = canvas()
    img[:] = ROAD
    a = np.radians(deg)
    u = np.array([-np.sin(a), -np.cos(a)])
    yy, xx = np.mgrid[0:img.shape[0], 0:img.shape[1]]
    q = np.stack([xx - ARROW[0], yy - (ARROW[1] - ahead_px)], -1)
    along, off = q @ u, np.abs(q @ np.array([-u[1], u[0]]))
    k = np.clip(along / fade_px, 0.0, 1.0)[..., None]
    img[(along >= 0) & (off <= 3.5)] = np.round(k * np.array(CYAN) + (1 - k) * np.array(ROAD))[(along >= 0) & (off <= 3.5)].astype(np.uint8)
    return img


def test_the_target_does_not_jump_in_the_middle_of_a_corner():
    """D77 (2026-12-20): with the limit at 30 deg two readings of the same line took turns, the target jumped from 15 to 52 deg to the
    left and the stick went to the stop."""
    def target(limit, deg):
        c = cfg()
        c.fade_beside_deg = limit
        return pursuit(real_path(MinimapRoute(c).process(slanting(deg)).route_xy, 0.0, 2.6), 5.0)[1]

    assert abs(target(30.0, 69) - target(30.0, 66)) > 15.0, "the picture must show the fault with the old limit"
    assert abs(target(cfg().fade_beside_deg, 69) - target(cfg().fade_beside_deg, 66)) < 6.0


@pytest.mark.parametrize("side", [1, -1])
def test_close_to_a_corner_the_faint_piece_is_still_used(side):
    """The bright part begins round the corner, 40 deg to the side; the faint piece still leads straight ahead."""
    img = canvas()
    top = ARROW[1] - 22
    img[top - 14:top + 14] = ROAD
    for along in range(0, 165):  # from the arrow up, then off to the side
        a = np.clip((along - 5) / 36, 0.0, 1.0)
        c = np.round(a * np.array(CYAN) + (1 - a) * np.array(ROAD)).astype(np.uint8)
        if along < 22:
            img[ARROW[1] - along, 147:154] = c
        else:
            img[top - 3:top + 4, ARROW[0] + side * (along - 22 + 3)] = c
    r, old = run(img).route_xy, unfaded().process(img).route_xy
    y = [side * float(np.interp(4.0, p[: int(np.argmax(p[:, 0])) + 1, 0], p[: int(np.argmax(p[:, 0])) + 1, 1])) for p in (old, r)]
    assert y[0] < -1.5 and abs(y[1]) < 0.6  # 4 m ahead: before, already into the corner; now straight


def test_the_way_to_the_line_does_not_become_steep():
    img = beside(12, 28)  # 18 deg to the bright line, up to 80 deg to the faint piece
    r, old = run(img).route_xy, unfaded().process(img).route_xy
    deg = [np.degrees(np.arctan2(-p[1][1], p[1][0])) for p in (old, r)]
    assert deg[0] + 4.0 < deg[1] < 38.0  # joins earlier than before, but not sideways


def test_a_line_cut_in_two_is_not_lost():
    """A short bright piece, then a bridge over the line: with the faint piece alone the route was too short and nothing was reported."""
    img = canvas()
    img[0:96, 147:154] = CYAN
    img[114:126, 147:154] = CYAN
    for y in range(126, ARROW[1] - 5):
        a = (ARROW[1] - 5 - y) / 22
        img[y, 147:154] = np.round(a * np.array(CYAN) + (1 - a) * np.array(ROAD)).astype(np.uint8)
    m = MinimapRoute(cfg())
    assert unfaded().process(img).found
    assert m.process(img).found


@pytest.mark.parametrize("bend_px,off_px", [(30, 16), (30, 18), (34, 18)])
@pytest.mark.parametrize("side", [1, -1])
def test_corner_is_kept_when_the_line_is_beside_us(side, bend_px, off_px):
    """D76 (2026-12-20): the line lies to the side the turn goes to, so the corner and the whole street after it are more than 30 deg to
    the side. All of that was skipped: a straight line from the car across the corner, turned in 8 m too early."""
    r = run(draw(side, car_off=-side * off_px, bend_px=bend_px)).route_xy
    far = r[int(np.argmax(np.abs(r[:, 1])))]
    i = int(np.argmin(np.abs(r[:, 1] - 0.5 * far[1])))  # half-way to the side we are on the new street, not still on the way there
    assert r[i, 0] > 0.85 * r[:, 0].max(), r.round(1).tolist()
