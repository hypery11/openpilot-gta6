"""Our car's place measured at the start, before it first drove: only for the on-foot check (2026-12-23, D205). A blocked
driver walked to our door during a 35 s false start hold; standing behind-left of our car, he was taken for the player on
foot and the leg ended, although Jason sat in the car (also D91, D129). Boxes from D205 at 42-43 s."""
from types import SimpleNamespace

from opbridge.egocar import EgoFinderConfig, StartPlace, on_foot

W, H = 1920, 1080


def det(name, box, conf=0.8):
    return SimpleNamespace(name=name, conf=conf, xyxy=(box[0] * W, box[1] * H, box[2] * W, box[3] * H))


OURS = (0.39, 0.52, 0.62, 0.87)  # our '97 as YOLO saw it, standing
CAR = det("car", OURS, 0.6)
MAN = det("person", (0.19, 0.53, 0.41, 0.99), 0.94)  # the angry driver behind-left of our car


def measured(n=6, step=0.5):
    sp = StartPlace(EgoFinderConfig())
    for k in range(n):
        sp.add(k * step, OURS, looks_on_foot=False)
    return sp


def test_d205_man_beside_our_standing_car_is_not_the_player():
    assert on_foot([MAN, CAR], W, H)  # as live in D205: no place to compare with
    sp = measured()
    assert sp.place is not None
    assert not on_foot([MAN, CAR], W, H, own=sp.place)


def test_needs_four_boxes_half_a_second_apart():
    sp = StartPlace(EgoFinderConfig())
    for k in range(10):
        sp.add(k * 0.1, OURS, looks_on_foot=False)  # 1 s of pictures at 10 Hz = 2 samples
    assert sp.place is None
    assert measured(4).place is not None


def test_pictures_that_look_on_foot_measure_nothing():
    # starting on foot behind a parked car: that car must not become "ours"
    sp = StartPlace(EgoFinderConfig())
    for k in range(10):
        sp.add(k * 0.5, OURS, looks_on_foot=True)
    sp.add(6.0, None, looks_on_foot=False)
    assert sp.place is None


def test_player_really_outside_is_still_found():
    # dragged out: the camera follows the player, our car is elsewhere in the picture
    sp = measured()
    beside = det("car", (0.62, 0.20, 1.0, 0.95))
    assert on_foot([det("person", (0.40, 0.20, 0.55, 0.95)), beside], W, H, own=sp.place)
    assert on_foot([det("person", (0.40, 0.20, 0.55, 0.95))], W, H, own=sp.place)


def test_reset_forgets_the_place():
    sp = measured()
    sp.reset()
    assert sp.place is None
