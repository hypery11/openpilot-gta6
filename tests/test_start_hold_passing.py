"""Start hold released when traffic in our direction drives past (opbridge/supervisor.py RedHold.start_passes, PassingTraffic).

2026-12-23, D203/D204: 60 s each standing in a motorway lane for a far red lamp while 9-10 vehicles drove past us."""
from opbridge.supervisor import PassingTraffic, RedHold


def _overtaker(pt, t0, x_end=0.56, x_start=0.75):
    """A car beside us (bottom at 0.80 of the picture) that drives on ahead and gets small near x_end, then is lost."""
    for i in range(16):  # 1.5 s at 10 Hz
        f = i / 15
        cx = x_start + (x_end - x_start) * f
        half_w, bottom = 0.12 * (1 - 0.8 * f), 0.80 - 0.30 * f
        pt.update(t0 + 0.1 * i, [(cx - half_w, bottom - 1.2 * half_w, cx + half_w, bottom)])
    for i in range(10):  # gone
        pt.update(t0 + 1.6 + 0.1 * i, [])
    return t0 + 2.6


def test_cars_driving_on_ahead_count():
    pt = PassingTraffic()
    t = 0.0
    for _ in range(3):
        t = _overtaker(pt, t)
    assert pt.count() == 3


def test_a_right_turner_and_a_parked_car_do_not_count():
    pt = PassingTraffic()
    t = _overtaker(pt, 0.0, x_end=0.85)  # turns away to the right
    for i in range(30):  # parked beside us: stays the same
        pt.update(t + 0.1 * i, [(0.70, 0.55, 0.95, 0.85)])
    for i in range(10):
        pt.update(t + 3.0 + 0.1 * i, [])
    assert pt.count() == 0


def _hold(h, t, seconds, passes, v=0.0):
    for i in range(int(seconds * 20)):
        h.update(t + i * 0.05, v, True, True, 0.0, t + i * 0.05, False, passes)
    return t + seconds


def test_start_hold_ends_after_three_passing_vehicles():
    h = RedHold()
    t = _hold(h, 0.0, 5, 0)
    assert h.holding
    t = _hold(h, t, 1, 2)
    assert h.holding
    t = _hold(h, t, 1, 3)
    assert not h.holding and h.given_up and "drove past" in h.why
    _hold(h, t, 5, 3)
    assert not h.holding  # not again for the same lamp


def test_after_driving_passing_traffic_does_not_release():
    """A stop after the car has driven is mostly a real light, and right turners pass on red."""
    h = RedHold()
    t = _hold(h, 0.0, 3, 0, v=5.0)  # drove
    t = _hold(h, t, 5, 0)
    assert h.holding and h.driven
    _hold(h, t, 5, 6)
    assert h.holding
