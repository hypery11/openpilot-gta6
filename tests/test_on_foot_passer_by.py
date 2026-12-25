"""A passer-by beside our car is not the player on foot (2026-12-20, D71): a pedestrian on the sidewalk, feet lower in the
picture than our car's bottom, ended a drive that was going well."""
from types import SimpleNamespace

from opbridge.egocar import on_foot, own_car_in_place

W, H = 1920, 1080
OWN = (0.375, 0.497, 0.609, 0.855)


def det(name, box, conf=0.8):
    return SimpleNamespace(name=name, conf=conf, xyxy=(box[0] * W, box[1] * H, box[2] * W, box[3] * H))


CAR = det("car", (0.39, 0.53, 0.58, 0.83))
PASSER_BY = det("person", (0.71, 0.49, 0.80, 0.97))
NEAR_PASSER_BY = det("person", (0.66, 0.49, 0.75, 0.97))


def test_passer_by_beside_our_own_car_is_not_the_player():
    assert on_foot([NEAR_PASSER_BY, CAR], W, H)  # without the measured place of our car: as before
    assert not on_foot([NEAR_PASSER_BY, CAR], W, H, own=OWN)
    assert own_car_in_place([CAR], W, H, OWN)


def test_player_outside_is_still_found():
    # dragged out: the camera follows the player, the car is somewhere else in the picture and much bigger
    beside = det("car", (0.62, 0.20, 1.0, 0.95))
    assert on_foot([det("person", (0.40, 0.20, 0.55, 0.95)), beside], W, H, own=OWN)
    assert on_foot([det("person", (0.40, 0.20, 0.55, 0.95))], W, H, own=OWN)
    # respawned in front of a parked truck
    truck = det("truck", (0.26, 0.15, 0.60, 0.75))
    assert on_foot([det("person", (0.64, 0.30, 0.78, 0.98)), truck], W, H, own=OWN)
    assert not own_car_in_place([truck, beside], W, H, OWN)


def test_no_measured_place_changes_nothing():
    assert not own_car_in_place([CAR], W, H, None)
    assert not on_foot([CAR], W, H, own=None)
    assert PASSER_BY.name == "person" and not on_foot([CAR], W, H, own=OWN)
