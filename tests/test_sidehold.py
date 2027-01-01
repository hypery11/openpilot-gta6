"""SideHold: route following waits while a vehicle is right beside us on the side it turns to (D92). Drawn boxes only."""
import numpy as np

from opbridge.crossing import SideConfig, SideHold, beside_box
from opbridge.turnassist import RouteFollower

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


def test_guard_lasts_with_the_real_follower():
    """D422 (2026-12-31), every drive since v0.8.0: told that the stick went to 0, the follower starts again from there, its next wish
    was 0.12, below guard_min_steer, and the guard let go after 0.05 s: 21 of 23 acts, before that 5 of 36."""
    f, s, dt, acting, sent = RouteFollower(), SideHold(), 0.05, [], []
    x = np.arange(0.0, 15.0, 0.5)
    line = np.stack([x, 0.06 * x**2], axis=1)  # bends away to the left
    for i in range(100):
        t = round(i * dt, 3)
        s.update(t, [COUPE_LEFT] if 1.0 <= t < 2.5 else [], None, 4.0, route=True)
        st, act = s.steer(t, f.step(t, line, 4.0, 0.0)[0], 4.0)
        if act:
            f.sent(st)
        acting.append(act)
        sent.append(st)
    assert sent[19] < -0.15 and all(acting[20:50]) and sent[20:50] == [0.0] * 30
    assert not any(acting[57:]) and sent[70] < -0.15


def test_guard_ends_when_the_wish_turns_away():
    s = SideHold()
    s.update(1.0, [COUPE_LEFT], None, 6.0, route=True)
    assert s.steer(1.0, -0.4, 6.0) == (0.0, True) and s.steer(1.05, -0.05, 6.0) == (0.0, True)
    assert s.steer(1.1, 0.05, 6.0) == (0.05, False) and s.steer(1.15, -0.05, 6.0) == (-0.05, False)
    s.steer(7.0, -0.4, 6.0)
    s.update(7.1, [COUPE_LEFT], None, 6.0, route=True)
    assert s.steer(7.1, -0.4, 6.0)[1]
    s.update(7.2, [], None, 6.0, route=False)  # openpilot drives again: the next time it takes a real wish to begin
    s.update(7.3, [COUPE_LEFT], None, 6.0, route=True)
    assert s.steer(7.3, -0.05, 6.0) == (-0.05, False)
