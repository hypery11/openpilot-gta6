"""A car waiting ahead at the edge of our lane, half hidden by our own wide pickup (2026-12-19, D16: dropped as "part of our own
car" for 1.7 s, rear-ended at 14 km/h)."""
import math
from types import SimpleNamespace

from opbridge.aeb import Aeb, AebConfig, Cam, obstacles

W, H = 1920, 1080
CAM = Cam(focal=0.5 * W / math.tan(math.radians(35)), width=W, height=H, height_m=3.1, pitch_deg=6.66)
EGO = (0.417, 0.525, 0.584, 0.897)
RED = [(147.98, (0.428, 0.501, 0.491, 0.634)), (148.08, (0.427, 0.495, 0.491, 0.641)), (148.18, (0.424, 0.498, 0.489, 0.650)),
       (148.28, (0.424, 0.498, 0.489, 0.650)), (148.38, (0.422, 0.515, 0.490, 0.655)), (148.48, (0.418, 0.505, 0.491, 0.674))]


def det(name, b, conf=0.4):
    return SimpleNamespace(name=name, conf=conf, xyxy=(b[0] * W, b[1] * H, b[2] * W, b[3] * H))


def test_the_car_is_seen_and_braked_for_in_time():
    cfg = AebConfig()
    aeb, modes = Aeb(cfg), []
    for t, b in RED:
        aeb.observe(t, obstacles([det("car", b)], EGO, CAM, cfg))
        modes.append(aeb.update(t, 4.1))
    assert modes[0] and modes[-1] == "brake"  # throttle off at once, brake with more than 4 m left
    assert aeb.obs.gap_m > 4.0


def test_driver_and_things_on_our_own_car_are_still_ours():
    cfg = AebConfig()
    driver = det("person", (0.432, 0.55, 0.47, 0.64))  # rear window, left seat
    cargo = det("car", (0.46, 0.54, 0.53, 0.66))  # in the middle of the bed
    assert obstacles([driver, cargo], EGO, CAM, cfg) == []
