"""Cross traffic while the bridge drives a turn (opbridge/crossing.py)."""
import math

from opbridge.crossing import CrossConfig, CrossTraffic, camera_yaw_rate

FW = 0.5 / math.tan(math.radians(35.0))
CAM = dict(focal_w=FW, aspect=16 / 9, height_m=3.1, pitch_deg=6.5)
EGO = (0.43, 0.55, 0.57, 0.86)

# Boxes YOLO saw in D19 (2026-12-19): (t, speed m/s, yaw rate, arrow deg, path curvature right positive, vehicles). The van comes
# from the left, the contact was at about 58.6 s
D19 = [
    (56.46, 0.81, -0.246, 0.7, -0.053, [('car', 0.84, (0.1958, 0.5691, 0.3254, 0.8049)), ('truck', 0.52, (0.4105, 0.5181, 0.5691, 0.8736)), ('car', 0.37, (0.0, 0.4823, 0.1371, 0.617))]),
    (56.79, 0.65, -0.218, 5.9, -0.129, [('car', 0.79, (0.0021, 0.4861, 0.1957, 0.633)), ('car', 0.65, (0.402, 0.5188, 0.5691, 0.8743)), ('car', 0.56, (0.0, 0.6069, 0.2863, 1.0)), ('car', 0.27, (0.1369, 0.608, 0.2854, 0.9444))]),
    (56.96, 0.83, -0.237, 5.8, -0.136, [('car', 0.82, (0.0231, 0.4899, 0.2252, 0.6337)), ('car', 0.75, (0.0, 0.6392, 0.2699, 0.9986)), ('truck', 0.5, (0.3996, 0.5194, 0.5687, 0.8736))]),
    (57.09, 1.26, -0.138, 6.0, -0.138, [('car', 0.79, (0.0, 0.675, 0.2453, 0.9993)), ('truck', 0.56, (0.4012, 0.5208, 0.5687, 0.8708))]),
    (57.19, 1.44, -0.109, 7.6, -0.139, [('car', 0.62, (0.0002, 0.7063, 0.2227, 0.9993)), ('car', 0.57, (0.4027, 0.5285, 0.5691, 0.8764)), ('car', 0.32, (0.0605, 0.4924, 0.2687, 0.6438))]),
    (57.29, 1.61, -0.079, 7.6, -0.14, [('car', 0.63, (0.4059, 0.5306, 0.5687, 0.8785)), ('car', 0.32, (0.0761, 0.4993, 0.2881, 0.6531))]),
    (57.43, 1.71, -0.027, 7.3, -0.14, [('car', 0.81, (0.098, 0.501, 0.3111, 0.6594)), ('car', 0.41, (0.4113, 0.541, 0.5668, 0.8646))]),
    (57.53, 1.85, 0.026, 6.5, -0.14, [('truck', 0.56, (0.1143, 0.5024, 0.3293, 0.6681)), ('car', 0.3, (0.4156, 0.5528, 0.5707, 0.8625))]),
    (57.63, 1.91, 0.098, 4.3, -0.14, [('truck', 0.52, (0.1265, 0.5038, 0.3461, 0.6743)), ('car', 0.49, (0.4195, 0.5521, 0.5754, 0.8576))]),
    (57.76, 1.7, 0.212, 0.8, -0.14, [('truck', 0.51, (0.1471, 0.5056, 0.3674, 0.6799)), ('truck', 0.39, (0.4227, 0.5337, 0.584, 0.8604))]),
    (57.86, 1.82, 0.353, -0.9, -0.14, [('car', 0.76, (0.1612, 0.5066, 0.3832, 0.6813)), ('car', 0.41, (0.4211, 0.5378, 0.5887, 0.8708))]),
    (57.96, 1.82, 0.416, -2.6, -0.14, [('car', 0.58, (0.1764, 0.5073, 0.4008, 0.684)), ('truck', 0.35, (0.4184, 0.5347, 0.5945, 0.9174))]),
    (58.06, 2.1, 0.447, -5.3, -0.14, [('car', 0.84, (0.1962, 0.5083, 0.4211, 0.6889)), ('truck', 0.32, (0.4176, 0.5319, 0.5988, 0.9181)), ('car', 0.32, (0.0, 0.5757, 0.0165, 0.6493))]),
    (58.19, 2.15, 0.464, -8.7, -0.14, [('car', 0.71, (0.0003, 0.5667, 0.0579, 0.6549)), ('car', 0.68, (0.2229, 0.5097, 0.4437, 0.6889)), ('truck', 0.49, (0.4156, 0.5361, 0.6066, 0.8653))]),
    (58.29, 2.02, 0.474, -9.6, -0.14, [('car', 0.82, (0.0, 0.5514, 0.0903, 0.6517)), ('car', 0.79, (0.243, 0.5087, 0.4508, 0.6924)), ('car', 0.36, (0.4129, 0.5344, 0.6082, 0.8625))]),
    (58.39, 1.23, 0.415, -9.5, -0.14, [('car', 0.83, (0.0, 0.5479, 0.1142, 0.6486)), ('car', 0.43, (0.2521, 0.509, 0.4539, 0.691)), ('car', 0.33, (0.4172, 0.5333, 0.5984, 0.8653))]),
]


def _box(ahead: float, right: float, width: float, high: float = 1.5):
    """Box of something ahead m in front of our bumper, seen by the chase camera."""
    d_rear = 3.1 / math.tan(math.radians(6.5) + math.atan2((EGO[3] - 0.5) * 9 / 16, FW))
    d = d_rear + 4.5 + ahead
    y1 = 0.5 + 16 / 9 * FW * math.tan(math.atan2(3.1, d) - math.radians(6.5))
    cx = 0.5 + FW * right / d
    return cx - 0.5 * FW * width / d, y1 - 16 / 9 * FW * high / d, cx + 0.5 * FW * width / d, y1


def _run(move, v=0.0, yaw=0.0, seconds=2.0, cfg=None, **kw):
    c, held = CrossTraffic(cfg), []
    for i in range(int(seconds * 12)):
        t = i / 12
        if c.update(t, [("car", 0.8, _box(*move(t)))], EGO, v, yaw, **CAM, **kw):
            held.append(t)
    return held


def test_van_of_d19_is_seen_in_time():
    c, first = CrossTraffic(), None
    for t, v, yaw, arrow, curv, cars in D19:
        ego = max((b for _, _, b in cars if abs(b[0] + b[2] - 1.0) < 0.2 and b[3] > 0.7), key=lambda b: b[3], default=EGO)
        if c.update(t, cars, ego, v, yaw, heading_deg=arrow, curv=curv, **CAM) and first is None:
            first = t
    assert first is not None and first < 57.6, first


def test_crossing_from_both_sides_stops_and_releases_afterwards():
    for side in (-1, 1):
        held = _run(lambda t, s=side: (3.0, s * (9.0 - 5.0 * t), 4.5), seconds=5.0)
        assert held and held[0] < 1.2 and held[-1] < 3.6, (side, held[:1], held[-1:])


def test_things_that_do_not_cross_are_left_alone():
    assert not _run(lambda t: (3.0, -6.0, 4.5))  # parked at the side
    assert not _run(lambda t: (3.0, -4.0 - 5.0 * t, 4.5))  # leaves
    assert not _run(lambda t: (20.0 - 8.0 * t, -3.5, 1.9))  # comes towards us in its own lane
    assert not _run(lambda t: (15.0, -12.0 + 4.0 * t, 4.5), v=0.0)  # crosses, but far ahead of where we are going


def test_own_turning_is_not_taken_for_traffic():
    """Turning left at 0.4 rad/s everything in the picture moves to the right: a parked car at 5 m/s."""
    def parked(t):
        return 4.0, -9.0 + 0.4 * (9.8 + 4.0) * t, 4.5

    assert not _run(parked, v=2.0, yaw=0.4)
    assert _run(parked, v=2.0, yaw=0.0)


def test_endless_traffic_does_not_hold_forever():
    cfg = CrossConfig(max_wait_s=4.0, pause_s=2.0)
    held = _run(lambda t: (3.0, -8.0 + 6.0 * (t % 1.2), 4.5), seconds=9.0, cfg=cfg)
    assert held and any(b - a > 1.5 for a, b in zip(held, held[1:]))


# Boxes YOLO saw in D75 (2026-12-20) while leaving a left turn: (t, speed m/s, the car's yaw rate, arrow deg, path curvature, camera
# pitch, our own box, vehicles). Everything on the left stands or comes towards us in the oncoming lanes
D75 = [
    (120.93, 3.75, 0.445, -17.1, 0.029, 6.55, (0.411, 0.533, 0.627, 0.801), [('car', 0.9, (0.019, 0.437, 0.228, 0.674)), ('car', 0.69, (0.177, 0.393, 0.259, 0.49)), ('car', 0.26, (0.0, 0.649, 0.113, 0.942))]),
    (121.08, 3.86, 0.331, -16.6, 0.028, 6.55, (0.416, 0.533, 0.623, 0.796), [('car', 0.9, (0.019, 0.44, 0.239, 0.683)), ('car', 0.71, (0.195, 0.396, 0.279, 0.494))]),
    (121.18, 3.98, 0.145, -15.4, 0.025, 6.55, (0.42, 0.534, 0.617, 0.797), [('car', 0.89, (0.014, 0.44, 0.246, 0.691)), ('car', 0.86, (0.216, 0.395, 0.293, 0.496))]),
    (121.28, 4.07, 0.015, -13.6, 0.017, 6.55, (0.423, 0.534, 0.614, 0.802), [('car', 0.9, (0.003, 0.441, 0.25, 0.713)), ('car', 0.85, (0.223, 0.397, 0.302, 0.498))]),
    (121.38, 4.14, -0.094, -12.2, 0.015, 6.55, (0.424, 0.532, 0.61, 0.802), [('car', 0.92, (0.0, 0.446, 0.249, 0.715)), ('car', 0.47, (0.226, 0.377, 0.308, 0.5))]),
    (121.48, 4.22, -0.185, -8.7, 0.012, 6.55, (0.428, 0.532, 0.606, 0.799), [('car', 0.91, (0.0, 0.447, 0.246, 0.726)), ('car', 0.8, (0.229, 0.401, 0.315, 0.501))]),
    (121.58, 4.03, -0.462, -7.9, 0.004, 6.55, (0.425, 0.532, 0.604, 0.799), [('car', 0.9, (0.0, 0.449, 0.243, 0.74)), ('car', 0.79, (0.228, 0.4, 0.317, 0.505))]),
    (121.73, 3.8, -0.506, -6.1, -0.007, 6.55, (0.424, 0.531, 0.602, 0.799), [('car', 0.91, (0.0, 0.452, 0.239, 0.744)), ('car', 0.7, (0.226, 0.403, 0.318, 0.506))]),
    (121.83, 3.6, -0.281, -6.0, -0.004, 6.55, (0.42, 0.53, 0.601, 0.803), [('car', 0.9, (0.0, 0.451, 0.232, 0.748)), ('car', 0.72, (0.222, 0.4, 0.318, 0.51))]),
    (121.93, 3.66, -0.134, -4.8, -0.001, 6.55, (0.418, 0.528, 0.599, 0.803), [('car', 0.84, (0.0, 0.456, 0.226, 0.761)), ('car', 0.72, (0.22, 0.402, 0.317, 0.515))]),
    (122.03, 3.69, -0.041, -4.1, -0.008, 6.55, (0.419, 0.529, 0.598, 0.8), [('car', 0.8, (0.0, 0.461, 0.222, 0.765)), ('car', 0.66, (0.22, 0.402, 0.317, 0.517))]),
    (122.13, 3.72, -0.005, -3.9, -0.014, 6.55, (0.418, 0.528, 0.598, 0.801), [('car', 0.74, (0.0, 0.469, 0.22, 0.771)), ('car', 0.53, (0.219, 0.404, 0.319, 0.519))]),
    (122.23, 3.74, 0.018, -3.9, -0.015, 6.55, (0.418, 0.528, 0.598, 0.803), [('car', 0.82, (0.0, 0.47, 0.213, 0.773)), ('car', 0.71, (0.217, 0.402, 0.319, 0.521))]),
]


def test_oncoming_cars_do_not_cross_because_the_camera_turns():
    """The chase camera lags behind the car in a corner and catches up afterwards. Corrected with the car's own yaw rate, a police car
    in the oncoming lane moved sideways at 7 m/s: full brake from 13 km/h for nothing."""
    def held(rate):
        c = CrossTraffic()
        return [t for t, v, yaw, arrow, curv, pitch, ego, cars in D75 if c.update(
            t, cars, ego, v, rate(yaw, arrow), heading_deg=arrow, curv=curv, **{**CAM, "pitch_deg": pitch})]

    assert held(lambda yaw, arrow: yaw), "the case must show the fault with the car's own yaw rate"
    assert not held(lambda yaw, arrow: camera_yaw_rate(arrow))
    assert camera_yaw_rate(None) == 0.0 and camera_yaw_rate(20.0) < 0.0  # car points right of the camera: the camera turns right
    assert camera_yaw_rate(179.0) == camera_yaw_rate(60.0)  # looking back: no such speed
