"""Our own car seen by YOLO in several pieces must not become an obstacle 0 m ahead (2026-12-19, D14)."""
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from opbridge.aeb import AebConfig, Cam, obstacles, own_box, own_car_lengths, whole_ego
from opbridge.egocar import EgoCarFinder, EgoFinderConfig, car_box, pick_ego

CAM = Cam(focal=1371.0, width=1920, height=1080, height_m=3.1, pitch_deg=6.5)
CFG = AebConfig()


def _dets(*boxes, name="car", conf=0.5):
    return [SimpleNamespace(name=name, conf=conf, xyxy=np.array([b[0] * 1920, b[1] * 1080, b[2] * 1920, b[3] * 1080])) for b in boxes]


def _ego(dets):
    return whole_ego(dets, pick_ego(dets, 1920, 1080, EgoFinderConfig()), CAM, CFG)


@pytest.mark.parametrize("boxes", [
    [(0.423, 0.683, 0.573, 0.871), (0.444, 0.537, 0.553, 0.691)],  # tailgate + cab (6.24 s)
    [(0.424, 0.684, 0.490, 0.843), (0.480, 0.681, 0.577, 0.863), (0.444, 0.577, 0.562, 0.703)],  # two halves + cab (9.56 s)
    [(0.444, 0.538, 0.552, 0.682), (0.424, 0.681, 0.495, 0.835), (0.482, 0.678, 0.574, 0.824)],  # cab picked first (7.2 s)
])
def test_pieces_of_our_own_pickup_are_one_car(boxes):
    dets = _dets(*boxes)
    ego = _ego(dets)
    assert ego[1] < 0.58 and ego[3] > 0.82 and ego[2] - ego[0] > 0.145
    assert obstacles(dets, ego, CAM, CFG) == []


def test_a_lead_behind_the_roof_of_a_whole_car_stays_an_obstacle():
    own, lead = (0.42, 0.55, 0.58, 0.87), (0.45, 0.47, 0.55, 0.57)
    dets = _dets(own, lead)
    assert _ego(dets) == pytest.approx(own)
    assert [round(o.gap_m) < 8 for o in obstacles(dets, own, CAM, CFG)] == [True]


def test_a_low_sports_car_does_not_swallow_the_lead_either():
    own, lead = (0.41, 0.61, 0.59, 0.87), (0.44, 0.47, 0.56, 0.63)  # roof 1.2 m high
    assert _ego(_dets(own, lead)) == pytest.approx(own)


def test_the_car_in_the_next_lane_is_not_our_other_half():
    own, beside = (0.446, 0.688, 0.559, 0.876), (0.550, 0.690, 0.660, 0.883)
    assert _ego(_dets(own, beside)) == pytest.approx(own)


def test_a_car_right_behind_us_is_not_picked_as_ours():
    own, behind = (0.412, 0.519, 0.575, 0.792), (0.249, 0.767, 0.621, 0.995)
    assert _ego(_dets(own, behind)) == pytest.approx(own)
    assert pick_ego(_dets(behind), 1920, 1080, EgoFinderConfig()) is not None  # nothing else there: keep it


def _px(*boxes, conf=0.4):
    return [SimpleNamespace(name="car", conf=conf, xyxy=np.array(b, float)) for b in boxes]


@pytest.mark.parametrize("boxes", [
    [(846, 592, 1077, 758), (794, 747, 1024, 947)],  # tailgate box misses its right part (6.1 s)
    [(848, 592, 1081, 758), (793, 738, 1128, 964)],  # tailgate reaches a little higher (18 s)
])
def test_dark_pickup_at_night_before_it_was_ever_measured(boxes):
    """D24, 2026-12-19: 30 s of braking for our own pickup on an empty road, from the first second of the drive."""
    dets = _px(*boxes)
    ego = own_box(_ego(dets), None, CAM, CFG)
    assert ego[1] < 0.56 and ego[3] > 0.87
    assert obstacles(dets, ego, CAM, CFG) == []


def test_only_our_cab_seen_gets_a_rear():
    cab = (841 / 1920, 592 / 1080, 1083 / 1920, 760 / 1080)
    ego = own_box(cab, None, CAM, CFG)
    assert ego == pytest.approx((0.40, cab[1], 0.60, 0.84))
    lead = _px((890, 500, 1030, 600))  # a car 6-7 m ahead, seen over the cab
    assert len(obstacles(lead, ego, CAM, CFG)) == 1


def test_own_box_keeps_whole_cars_and_the_measurement():
    whole, measured = (0.42, 0.55, 0.58, 0.87), (0.41, 0.53, 0.59, 0.88)
    assert own_box(whole, None, CAM, CFG) == whole
    assert own_box(None, measured, CAM, CFG) == measured
    assert own_box(None, None, CAM, CFG) == (0.40, 0.52, 0.60, 0.84)
    assert own_box(whole, measured, CAM, CFG) == measured
    assert own_box(whole, (0.7, 0.5, 0.9, 0.8), CAM, CFG) == whole


TALL = 1.64  # the lifted pickup's camera, 5.1 m high in the 3.1 m geometry


def _tall(boxes, cfg):
    dets, cam = _dets(*boxes, conf=0.47), Cam(focal=1371.0, width=1920, height=1080, height_m=3.1 * TALL, pitch_deg=6.5)
    ego = own_box(whole_ego(dets, pick_ego(dets, 1920, 1080, EgoFinderConfig()), cam, cfg), None, cam, cfg)
    return obstacles(dets, ego, cam, cfg)


@pytest.mark.parametrize("boxes", [
    [(0.423, 0.683, 0.573, 0.871), (0.444, 0.537, 0.553, 0.691)],
    [(0.424, 0.684, 0.490, 0.843), (0.480, 0.681, 0.577, 0.863), (0.444, 0.577, 0.562, 0.703)],
    [(0.444, 0.538, 0.552, 0.682), (0.424, 0.681, 0.495, 0.835), (0.482, 0.678, 0.574, 0.824)],
    [(0.410, 0.690, 0.590, 0.945), (0.438, 0.545, 0.564, 0.724)],  # 2026-12-30, D414: braked for this cab most of the first 60 s
])
def test_pieces_are_one_car_with_a_high_camera_too(boxes):
    """The same pictures as above: a tall vehicle's camera is higher and farther away, the picture of our own car is the same."""
    assert _tall(boxes, own_car_lengths(CFG, TALL)) == []


def test_a_high_camera_sees_the_same_gap_in_its_own_metres():
    own, lead = (0.41, 0.52, 0.59, 0.87), (0.62, 0.42, 0.68, 0.50)
    wide = replace(CFG, corridor_m=30.0)
    near = obstacles(_dets(lead), own, CAM, wide)[0].gap_m
    cam = Cam(focal=1371.0, width=1920, height=1080, height_m=3.1 * TALL, pitch_deg=6.5)
    far = obstacles(_dets(lead), own, cam, own_car_lengths(wide, TALL))[0].gap_m
    assert far == pytest.approx(near * TALL) and own_car_lengths(CFG, 1.0) is CFG


CAB, TAILGATE, WHOLE = (0.438, 0.545, 0.564, 0.724), (0.410, 0.690, 0.590, 0.953), (0.407, 0.542, 0.586, 0.954)  # D414, D415


def test_a_part_is_never_measured_as_the_whole_car():
    """2026-12-30 (D415): the cab alone became the measured car. openpilot had the tailgate on its road, and at 41 km/h the emergency
    brake hit for the cab."""
    f = EgoCarFinder(detector=object())
    for k in range(20):
        f.add(0.5 * k, CAB if k % 2 else TAILGATE)
        assert f.estimate(0.5 * k) is None and f.whole is None
    for k in range(20, 26):
        f.add(0.5 * k, WHOLE)
    assert f.estimate(13.0) is not None and f.whole == pytest.approx(WHOLE)
    f.reset()
    f.add(14.0, CAB)
    assert not f.boxes, "another car: from the beginning"


def test_a_vehicle_that_really_is_that_low_is_measured_in_the_end():
    f, low = EgoCarFinder(detector=object()), (0.42, 0.65, 0.58, 0.85)
    for k in range(80):
        f.add(0.5 * k, low)
    assert f.estimate(40.0) is not None and f.whole == pytest.approx(low)


@pytest.mark.parametrize("k", [1.0, TALL])
@pytest.mark.parametrize("ours", [CAB, TAILGATE])
def test_cab_and_tailgate_seen_one_at_a_time(ours, k):
    """The other piece in the next picture is not a car ahead, before our car was ever measured."""
    cam, cfg = Cam(focal=1371.0, width=1920, height=1080, height_m=3.1 * k, pitch_deg=6.5), own_car_lengths(CFG, k)
    ego = own_box(whole_ego(_dets(ours), ours, cam, cfg), None, cam, cfg)
    for other in (CAB, TAILGATE):
        assert obstacles(_dets(other), ego, cam, cfg) == []


def test_the_cab_above_the_detected_box_is_ours_once_the_roof_is_measured():
    """2027-01-02 (D437, pickup, 174-197 s): YOLO's box of our car ends at the roll bar, the measured roof 0.05 higher. The cab between
    the two was "a car 0.0 m ahead": we stood three times with an empty lane in front of us."""
    c = EgoFinderConfig()
    mask, seen = (0.389, 0.509, 0.606, 0.919), (0.417, 0.579, 0.576, 0.869)
    k = 1.5
    cam, cfg = Cam(focal=1371.0, width=1920, height=1080, height_m=3.1 * k, pitch_deg=6.5), own_car_lengths(CFG, k)
    for cab in ((0.451, 0.535, 0.563, 0.607), (0.459, 0.527, 0.546, 0.590)):
        ego = own_box(seen, car_box(mask, 0.057, c), cam, cfg)
        assert obstacles(_dets(cab, conf=0.35), ego, cam, cfg) == []
    lead = (0.47, 0.44, 0.53, 0.53)  # a real car just beyond the roof stays
    assert len(obstacles(_dets(lead), ego, cam, cfg)) == 1


def test_car_box_without_a_measured_roof_is_the_detected_box():
    c = EgoFinderConfig()
    mask = (0.38, 0.49, 0.62, 0.90)
    assert car_box(mask, c.margin_top, c) == pytest.approx((0.40, 0.52, 0.60, 0.88))
    assert car_box(mask, 0.012, c)[1] == pytest.approx(0.49 + c.roof_margin)
    assert car_box(mask, -0.004, c)[1] == pytest.approx(0.486), "the detected box reaches higher than the measured roof: keep it"
