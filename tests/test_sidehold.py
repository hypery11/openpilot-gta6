"""SideHold: route following waits while a vehicle is right beside us on the side it turns to (D92). Drawn boxes only."""
from opbridge.crossing import SideConfig, SideHold, beside_box

VAN_RIGHT = ("truck", 0.8, (0.86, 0.45, 1.0, 0.96))  # D92 192.8 s: van coming up in the lane to our right
CAR_AHEAD = ("car", 0.9, (0.45, 0.30, 0.60, 0.48))
CAR_LEFT = ("car", 0.7, (0.02, 0.42, 0.24, 0.78))
MINIMAP = ("car", 0.5, (0.0, 0.66, 0.25, 0.98))  # the minimap corner read as a car


def run(boxes_at, side="right", v=0.5, t_end=10.0, dt=0.1):
    s, out = SideHold(), []
    for i in range(int(round(t_end / dt)) + 1):
        t = round(i * dt, 3)
        out.append((t, s.update(t, boxes_at(t), side, v)))
    return s, out


def test_box_beside_on_turn_side_only():
    assert beside_box([VAN_RIGHT], "right") is not None
    assert beside_box([VAN_RIGHT], "left") is None
    assert beside_box([CAR_LEFT], "left") is not None
    assert beside_box([CAR_AHEAD], "right") is None and beside_box([CAR_AHEAD], "left") is None
    assert beside_box([MINIMAP], "left") is None


def test_van_passing_holds_then_lets_go():
    _, out = run(lambda t: [VAN_RIGHT] if 1.0 <= t < 2.5 else [])
    held = [t for t, h in out if h]
    assert held[0] == 1.0 and 2.5 <= held[-1] <= 3.0


def test_parked_truck_waits_at_most_max_wait():
    c = SideConfig()
    _, out = run(lambda t: [VAN_RIGHT], t_end=12.0)
    first = [t for t, h in out if h and t < c.max_wait_s + c.pause_s]
    assert first[0] == 0.0 and first[-1] <= c.max_wait_s + 0.2
    assert not any(h for t, h in out if c.max_wait_s + 0.2 < t < c.max_wait_s + c.pause_s)


def test_no_hold_when_moving_or_not_turning():
    _, out = run(lambda t: [VAN_RIGHT], v=3.0)
    assert not any(h for _, h in out)
    _, out = run(lambda t: [VAN_RIGHT], side=None)
    assert not any(h for _, h in out)


def test_car_ahead_never_holds():
    _, out = run(lambda t: [CAR_AHEAD])
    assert not any(h for _, h in out)


COUPE_LEFT = ("car", 0.8, (0.01, 0.57, 0.42, 1.0))  # D94 35.0 s: car coming up in the left-turn lane beside us


def guard_run(boxes_at, st=-0.4, v=6.0, t_end=10.0, dt=0.1):
    s, out = SideHold(), []
    for i in range(int(round(t_end / dt)) + 1):
        t = round(i * dt, 3)
        s.update(t, boxes_at(t), None, v, route=True)
        out.append((t, *s.steer(t, st, v)))
    return out


def test_guard_stops_steering_into_car_beside():
    out = guard_run(lambda t: [COUPE_LEFT] if 1.0 <= t < 2.0 else [])
    acting = [t for t, _, a in out if a]
    assert acting[0] == 1.0 and acting[-1] <= 2.3
    assert all(st == 0.0 for t, st, a in out if a)
    assert all(st == -0.4 for t, st, a in out if not a)


def test_guard_only_toward_the_occupied_side():
    out = guard_run(lambda t: [COUPE_LEFT], st=0.4)
    assert not any(a for _, _, a in out)
    out = guard_run(lambda t: [COUPE_LEFT], st=-0.1)
    assert not any(a for _, _, a in out)


def test_guard_gives_up_after_max_s():
    c = SideConfig()
    out = guard_run(lambda t: [COUPE_LEFT], t_end=6.0)
    acting = [t for t, _, a in out if a]
    assert acting[-1] <= c.guard_max_s + 0.2


def test_guard_not_without_route_following():
    s = SideHold()
    s.update(1.0, [COUPE_LEFT], None, 6.0, route=False)
    assert s.steer(1.0, -0.4, 6.0) == (-0.4, False)
