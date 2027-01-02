"""Red lights found by the large detector in the whole picture (opbridge/redlight.py: red_signal, find_red, still_red).

2027-01-02: 96 red-light holds of 262 drives labelled by eye without seeing a score. The small detector, asked about an enlarged piece around every red spot,
took 31 of 47 tower lamps, tail lights and signs for a light and missed 5 of 38 real ones."""
from types import SimpleNamespace as NS

import cv2
import numpy as np
import pytest

from opbridge.redlight import LIGHT_CONF, MIN_CONF, find_red, lamps, red_signal, signal_lamps, still_red
from opgta6.vision.detector import ObjectDetector

RED, GREEN = (45, 40, 215), (60, 230, 60)


def street(*lit, width=1920):
    """lit: (colour, (x, y), (width, height)) in px at 1920 wide"""
    s = width / 1920
    b = np.full((int(1080 * s), width, 3), (150, 140, 135), np.uint8)
    for colour, (x, y), (w, h) in lit:
        b[round(y * s):round((y + h) * s), round(x * s):round((x + w) * s)] = colour
    return b


def light(x0, y0, x1, y1, conf):
    return NS(name="traffic light", conf=conf, xyxy=np.array((x0, y0, x1, y1), np.float32))


LAMP = (RED, (1160, 280), (10, 10))


def test_a_light_counts_when_a_red_lamp_is_in_it():
    conf, lamp = red_signal(street(LAMP), [light(1155, 275, 1175, 320, 0.4)])
    assert conf == pytest.approx(0.4) and abs(lamp[0] - 1160) < 2 and abs(lamp[1] - 280) < 2


@pytest.mark.parametrize("lit, found", [
    ((GREEN, (1160, 300), (10, 10)), [(1155, 275, 1175, 320, 0.9)]),  # our light is green
    (LAMP, []),  # a red spot that is no traffic light: tower lamp, tail light
    (LAMP, [(800, 275, 820, 320, 0.9)]),  # the light is somewhere else
])
def test_neither_a_lamp_nor_a_light_alone_counts(lit, found):
    assert red_signal(street(lit), [light(*q) for q in found]) == (0.0, None)


def test_the_surest_light_is_taken():
    conf, lamp = red_signal(street(LAMP, (RED, (700, 280), (10, 10))), [light(695, 275, 715, 320, 0.2), light(1155, 275, 1175, 320, 0.5)])
    assert conf == pytest.approx(0.5) and abs(lamp[0] - 1160) < 2


def test_the_picture_may_be_smaller():
    conf, lamp = red_signal(street(LAMP, width=1280), [light(770, 183, 784, 214, 0.4)])
    assert conf == pytest.approx(0.4) and abs(lamp[0] - 1160 / 1.5) < 2


def test_each_detector_has_its_own_question_and_limit():
    """The large one has seen the whole picture already: it is not asked again. The small one is asked about the enlarged pieces, as before."""
    asked = []
    large = NS(large=True, lights=lambda: [light(1155, 275, 1175, 320, LIGHT_CONF + 0.01)], detect_lights=lambda p: asked.append(p) or [])
    conf, lamp = find_red(street(LAMP), large)
    assert lamp is not None and not asked
    large.lights = lambda: [light(1155, 275, 1175, 320, LIGHT_CONF - 0.01)]
    assert find_red(street(LAMP), large)[1] is None

    def pieces(conf):
        return lambda p: [light(225, 136, 265, 152, conf)] if p.shape[:2] == (288, 480) else []

    assert find_red(street(LAMP), NS(large=False, detect_lights=pieces(MIN_CONF + 0.01)))[1] is not None
    assert find_red(street(LAMP), NS(large=False, detect_lights=pieces(MIN_CONF - 0.01)))[1] is None


def test_a_lamp_with_a_pale_core_is_still_lit():
    """2026-12-26, D376, 62-70 s: two lights red the whole time. By day the core is cream and the ring broken: lamps() gave 6 x 7, 4 x 5 or nothing in turn, the
    lamp was 'out' after 8 s, and the car would have gone 4 s before green. signal_lamps() had 6 x 7 in every picture."""
    b = street()
    cv2.circle(b, (1165, 285), 6, RED, 1)
    cv2.circle(b, (1165, 285), 4, (200, 225, 250), -1)
    b[284:287, 1158:1172] = (200, 225, 250)  # the ring is broken on both sides
    known = signal_lamps(b)[0]
    assert known and not any(abs(z[2] - known[0][2]) < 3 and abs(z[3] - known[0][3]) < 3 for z in lamps(b, 200))
    assert still_red(b, known[0])
    assert not still_red(street(), known[0])


def test_the_lights_come_from_the_look_the_detector_has_just_taken():
    """No second inference: 20 ms in which the emergency brake would see nothing."""
    d, n = ObjectDetector.__new__(ObjectDetector), []
    d.names = {2: "car", 9: "traffic light"}
    d.class_ids, d._thr, d._min_thr = np.array([2, 9]), np.full(10, 0.35, np.float32), 0.35
    d.end2end, d._geom, d.in_h, d.in_w = True, None, 544, 960
    d.cfg = NS(roi_norm=(0, 0, 1, 1), pad_value=114, night_mean=35.0, iou=0.5, min_box_px=4)
    d.night_gamma, d._canvas = 1.0, np.zeros((544, 960, 3), np.uint8)
    d.worker = NS(predict=lambda x: n.append(1) or np.array([[[100, 100, 200, 200, 0.9, 2], [580, 140, 590, 160, 0.12, 9]]], np.float32))
    assert [x.name for x in d.detect(street())] == ["car"]
    assert [(x.name, round(x.conf, 2)) for x in d.lights()] == [("traffic light", 0.12)]
    assert len(n) == 1 and [x.name for x in d.detect(street())] == ["car"]
