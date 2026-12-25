"""Slowing down for a navigation turn: openpilot's cruise only brakes at 0.5 m/s², so the bridge adds what is missing (opbridge/turnassist.py)."""
import pytest

from opbridge.navinstr import TurnInstr
from opbridge.turnassist import TurnAssist


def _drive(v0_kph, d0, lag_s=0.7, dt=0.05):
    """Car on a straight road towards the turn; it follows the requested deceleration after lag_s. Returns (entry km/h at start_m, strongest request)."""
    ta, v, d, t, queue, top = TurnAssist(), v0_kph / 3.6, d0, 0.0, [], 0.0
    while d > ta.cfg.start_m and t < 60:
        ta.update(t, TurnInstr("right", round(d)), 0.0, v, True)
        a = ta.decel(v)
        top = max(top, a)
        queue.append(a)
        a_now = queue.pop(0) if len(queue) > lag_s / dt else 0.0
        v = max(v - a_now * dt, 2.0)
        d -= v * dt
        t += dt
    return v * 3.6, top


@pytest.mark.parametrize("v0", [30, 45, 60, 75])
def test_reaches_the_corner_slowly_enough_from_any_speed(v0):
    entry, top = _drive(v0, 150.0)
    assert entry < 22 and top < 2.6


def test_an_instruction_that_appears_late_brakes_harder():
    # 2026-12-19 live: "turn right in 63 m" at 53 km/h, entered the corner at 51 km/h
    entry, top = _drive(53, 63.0)
    assert entry < 26 and 1.5 < top <= 3.0


def test_the_approach_starts_earlier_when_fast():
    slow, fast = TurnAssist(), TurnAssist()
    assert slow.update(0.0, TurnInstr("right", 90.0), 0.0, 8.0, True) == ""
    assert fast.update(0.0, TurnInstr("right", 90.0), 0.0, 17.0, True) == "approach"


def test_no_braking_when_openpilot_can_do_it_or_no_turn_is_near():
    ta = TurnAssist()
    assert ta.decel(17.0) == 0.0
    ta.update(0.0, TurnInstr("right", 60.0), 0.0, 6.0, True)
    assert ta.phase == "approach" and ta.decel(6.0) == 0.0 and ta.decel(3.0) == 0.0


def _approach_with_lagging_speed(v0_kph, d0, est_lag_s, dt=0.05, read_every=0.2):
    """Same approach, but the speed estimate is est_lag_s old, the distance is read every read_every s, and the car brakes like
    the one in the game: at least 2 m/s² as soon as the throttle is released (engine braking), also when openpilot only asks
    for -0.5. Returns the slowest real speed (km/h) before start_m, the speed there and the time taken."""
    ta, v, d, t, queue, seen = TurnAssist(), v0_kph / 3.6, d0, 0.0, [], []
    slowest, shown, t_read = 99.0, round(d0), 0.0
    while d > ta.cfg.start_m and t < 60:
        seen.append(v)
        est = seen[max(0, len(seen) - 1 - int(est_lag_s / dt))]
        if t - t_read >= read_every:
            shown, t_read = round(d), t
        ta.update(t, TurnInstr("left", shown), 0.0, est, True)
        a, hold = ta.decel(est), ta.hold_accel(est)
        queue.append(-max(a, 2.0) if a > 0 else (hold if hold is not None else -2.0))
        a_now = queue.pop(0) if len(queue) > 0.5 / dt else 0.0
        v = max(v + a_now * dt, 0.0)
        slowest = min(slowest, v * 3.6)
        d -= v * dt
        t += dt
    return slowest, v * 3.6, t


@pytest.mark.parametrize("v0,d0", [(59, 91.0), (45, 80.0), (70, 130.0)])
def test_a_late_speed_estimate_does_not_stop_the_car_before_the_corner(v0, d0):
    # 2026-12-19 live (opbridge_20261219_120715): 59 km/h at 91 m, all but stopped 18 m before the corner
    slowest, entry, t = _approach_with_lagging_speed(v0, d0, 1.2)
    assert slowest > 7 and entry < 26 and t < 30


def test_that_simulation_stalls_without_the_two_rules(monkeypatch):
    # guards the test above: with the logic driven on 2026-12-19 the simulated car must stop short of the corner, as the real one did
    monkeypatch.setattr(TurnAssist, "approach_speed", lambda self, v: v)
    monkeypatch.setattr(TurnAssist, "hold_accel", lambda self, v: None)
    assert _approach_with_lagging_speed(59, 91.0, 1.2)[0] < 3


def test_the_countdown_caps_the_speed_estimate_only_while_it_is_being_read():
    ta, t, d = TurnAssist(), 0.0, 60.0
    while t < 2.0:  # 6 m/s on screen, 11.7 m/s estimated
        ta.update(t, TurnInstr("left", round(d)), 0.0, 11.7, True)
        t, d = t + 0.1, d - 0.6
    assert 6.0 < ta.approach_speed(11.7) < 8.2
    assert ta.approach_speed(3.0) == 3.0  # never raises the estimate
    for _ in range(8):  # reading fails: back to the estimate
        t += 0.1
        ta.update(t, None, 0.0, 11.7, True)
    assert ta.approach_speed(11.7) == 11.7


def test_holding_the_corner_speed():
    ta = TurnAssist()
    assert ta.hold_accel(3.0) is None  # no approach
    ta.update(0.0, TurnInstr("right", 40.0), 0.0, 8.0, True)
    assert ta.hold_accel(8.0) is None  # still too fast
    assert ta.hold_accel(15 / 3.6) == 0.0
    assert 0.3 < ta.hold_accel(2.0) <= 0.8


def _eager_openpilot(v0_kph, d0, limit=True, lag_s=0.6, dt=0.05):
    """openpilot wants 2 m/s² all the way to the corner (no car ahead, green light), the car follows lag_s later.
    (fastest within 26 m of it, speed at start_m, time)"""
    ta, v, d, t, fastest, queue = TurnAssist(), v0_kph / 3.6, d0, 0.0, 0.0, []
    while d > ta.cfg.start_m and t < 60:
        ta.update(t, TurnInstr("left", round(d)), 0.0, v, True)
        a, most = 2.0, ta.accel_limit(v)
        if limit and most is not None:
            a = min(a, most)
        if ta.decel(v) > 0:
            a = -ta.decel(v)
        elif a <= -0.5:
            a = -2.0  # throttle released: engine braking in the game
        queue.append(a)
        v = max(0.0, v + (queue.pop(0) if len(queue) > lag_s / dt else 0.0) * dt)
        d -= v * dt
        t += dt
        fastest = max(fastest, v) if d < 26 else fastest
    return fastest * 3.6, v * 3.6, t


@pytest.mark.parametrize("v0, d0", [(11, 28.0), (11, 60.0), (37, 39.0), (51, 72.0), (60, 120.0)])
def test_openpilot_does_not_speed_up_again_before_the_corner(v0, d0):
    # 2026-12-19 live (opbridge_20261219_125226): 11 km/h at 28 m, then 27 km/h at 18 m
    fastest, entry, t = _eager_openpilot(v0, d0)
    assert entry < 22 and t < 25
    old_fastest, old_entry, _ = _eager_openpilot(v0, d0, limit=False)
    assert entry < old_entry - 3 and fastest <= old_fastest


def test_the_limit_only_exists_while_approaching():
    assert TurnAssist().accel_limit(10.0) is None
