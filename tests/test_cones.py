"""Orange cone / barricade detection on the chase camera (opbridge/cones.py) and its use as an AEB obstacle."""

from types import SimpleNamespace

import numpy as np

from opbridge.cones import cone_boxes

W, H = 1920, 1080
ORANGE = (0, 90, 255)  # BGR, H ~11, S 255, V 255
WHITE = (240, 240, 240)
ROAD = (90, 90, 95)


def frame():
    img = np.zeros((H, W, 3), np.uint8)
    img[:] = ROAD
    img[: int(0.45 * H)] = (200, 160, 120)  # sky
    return img


def cone(img, x, y, w=30, h=60):
    img[y:y + h, x:x + w] = ORANGE
    img[y + h // 3:y + h // 3 + 8, x:x + w] = WHITE  # reflective band splits the orange


def test_a_cone_on_the_road_is_one_detection():
    img = frame()
    cone(img, 1300, 700)  # right of our car
    out = cone_boxes(img, ego=(0.40, 0.52, 0.60, 0.86))
    assert len(out) == 1 and out[0].name == "cone"
    x0, y0, x1, y1 = out[0].xyxy
    assert abs(x0 - 1300) <= 4 and abs(y1 - 760) <= 4


def test_orange_in_the_sky_on_our_car_in_the_minimap_or_on_a_car_is_ignored():
    img = frame()
    cone(img, 1000, 200)  # above the horizon (sunset, signs)
    cone(img, 900, 700)  # inside our own car's box
    cone(img, 100, 950)  # the minimap
    cone(img, 1500, 650)  # an orange car's door
    car = SimpleNamespace(name="car", conf=0.8, xyxy=(1450, 600, 1650, 760))
    assert cone_boxes(img, ego=(0.40, 0.52, 0.60, 0.86), dets=[car]) == []


def test_a_cone_in_the_path_is_an_aeb_obstacle():
    from opbridge.aeb import AebConfig, Cam, obstacles

    img = frame()
    cone(img, 945, 520, w=30, h=40)  # straight ahead, a few metres past our bonnet
    cones = cone_boxes(img, ego=(0.40, 0.52, 0.60, 0.86))
    cam = Cam(focal=1371.0, width=W, height=H, height_m=3.1, pitch_deg=6.5)
    obs = obstacles(cones, (0.40, 0.60, 0.60, 0.86), cam, AebConfig())
    assert obs and obs[0].name == "cone" and obs[0].how == "ground"


def test_red_tail_lights_are_not_cones():
    img = frame()
    img[700:730, 1300:1340] = (10, 10, 230)  # saturated red (H ~1): a tail light, not a cone
    assert cone_boxes(img, ego=(0.40, 0.52, 0.60, 0.86)) == []


def test_a_cone_hidden_under_our_roof_is_not_an_aeb_obstacle():
    from opbridge.aeb import AebConfig, Cam, obstacles

    ego = (0.40, 0.52, 0.60, 0.86)
    tail = SimpleNamespace(name="cone", conf=0.6, xyxy=(0.45 * W, 0.62 * H, 0.48 * W, 0.66 * H))  # on our own car
    cam = Cam(focal=1371.0, width=W, height=H, height_m=3.1, pitch_deg=6.5)
    assert obstacles([tail], ego, cam, AebConfig()) == []


def test_the_detector_is_off_at_night_under_sodium_lights():
    img = frame()
    img[int(0.45 * H):] = (8, 24, 48)  # dark road with an orange cast (V ~48, like cycle 82 at night)
    cone(img, 1300, 700)
    assert cone_boxes(img, ego=(0.40, 0.52, 0.60, 0.86)) == []
