"""Slowing down with the throttle released must follow the request, not just exceed it (opbridge/actuators.py: SpeedTracker); 2026-12-19, D31."""
import pytest

from opbridge.actuators import RELEASE_S, ROLL_THROTTLE, ActuatorMapper, Brake, SpeedTracker, roll_decel, self_stop

DT = 0.05


def _own(v):
    """The game's own braking (m/s²) with R2 released, or with any L2 that works"""
    return 1.2 if v > 9 else 1.2 + 0.4 * (9 - v) if v > 6 else 2.4 + 0.6 * (6 - v) if v > 4 else 3.6 + 0.4 * (4 - v)


def _slow(ask, uphill=0.0, v=13.0, seconds=6.0, hold=0.43):
    """Heavy car (2.4 m/s2 per throttle, coasting 1.2, 1.5 + 8 per L2, 0.5 s trigger lag) -> (mean deceleration after 1.5 s, trigger pairs)"""
    tr = SpeedTracker(throttle_max=0.8)
    tr.i, tr.v_ref, thr_eff, vs, out = hold, v, hold, [], []
    for _ in range(int(seconds / DT)):
        thr, brk = tr.step(v, ask, v, DT)
        thr_eff += DT / (0.5 + DT) * (thr - thr_eff)
        push = max(-1.2, 2.4 * thr_eff - 0.079 * v)
        if brk > 0.025 or thr < 0.022:
            push = min(push, -_own(v), -1.5 - 8.0 * brk if brk > 0.025 else 0.0)
        v = max(0.0, v + (push - uphill) * DT)
        vs.append(v)
        out.append((thr, brk))
    k = int(1.5 / DT)
    return (vs[-1] - vs[k]) / ((len(vs) - 1 - k) * DT), out


@pytest.mark.parametrize("uphill", [0.0, 0.8])
def test_a_moderate_request_is_followed_not_exceeded(uphill):
    """Uphill the old version turned -0.6 into -2.2 and stood still on an empty ramp."""
    real, out = _slow(-0.6, uphill)
    assert -1.1 < real < -0.4
    assert not any(t > ROLL_THROTTLE and b > 0 for t, b in out)


def test_a_strong_request_gets_no_throttle_and_enough_brake():
    real, out = _slow(-2.0)
    assert real < -1.8
    assert all(t <= ROLL_THROTTLE for t, _ in out[5:])


def test_no_brake_while_already_slower_than_the_reference():
    tr = SpeedTracker()
    tr.i, tr.v_ref = 0.4, 11.4
    thr, brk = tr.step(10.0, -1.3, 10.0, DT)
    assert brk == 0.0 and 0.0 < thr < 0.4
    tr.v_ref = 11.4
    assert tr.step(10.0, -1.6, 10.0, DT) == (ROLL_THROTTLE, 0.0)  # strong request: only the brake is released


def test_no_throttle_at_low_speed():
    """stopping a little early is fine, creeping into the junction is not"""
    tr = SpeedTracker()
    tr.i, tr.v_ref = 0.4, 6.0
    assert tr.step(4.5, -0.8, 4.5, DT) == (ROLL_THROTTLE, 0.0)


def test_faster_than_the_reference_still_brakes():
    tr = SpeedTracker()
    tr.i, tr.v_ref = 0.4, 8.0
    thr, brk = tr.step(10.0, -0.8, 10.0, DT)
    assert thr == ROLL_THROTTLE and brk > 0.0


def test_ahead_of_the_reference_while_asked_to_accelerate_eases_off_without_l2():
    """2026-12-23 D156: the estimate overshot the true speed after the start and ran ahead of the reference (which rises only
    at the planned 2 m/s2); openpilot asked +2.0, the tracker pressed L2 0.05-0.11 (9.3 s in that drive)."""
    tr = SpeedTracker()
    tr.i, tr.v_ref = 0.25, 8.0
    thr, brk = tr.step(10.0, 2.0, 10.0, DT)
    assert brk == 0.0 and 0.0 < thr <= 0.3


def _cruise(slope, alpha=4.0, drag=0.075, coast=1.2, swing=0.0, seconds=90.0, v_set=60 / 3.6):
    """Closed loop at a set speed, slope in m/s2 (negative = downhill), the measured speed swings by +-swing m/s -> speeds, pedals, true accelerations"""
    import math
    tr = SpeedTracker(throttle_max=0.8)
    tr.i, v, te, out = 0.3, v_set, 0.3, []
    for k in range(int(seconds / DT)):
        m = v + swing * math.sin(2 * math.pi * k * DT / 6.0)
        thr, brk = tr.step(m, max(-0.5, min(2.0, v_set - m)), m, DT)
        te += DT / (0.8 + DT) * (thr - te)
        a = max(alpha * te - drag * v, -coast) - 8.0 * brk - slope
        v = max(0.0, v + a * DT)
        out.append((v, thr, brk, a))
    return out


@pytest.mark.parametrize("alpha,drag,coast", [(4.0, 0.075, 1.2), (2.4, 0.079, 0.7)])
def test_a_long_way_downhill_is_held_with_the_brake(alpha, drag, coast):
    """10 % downhill: the engine brake alone is not enough for a heavy car, so the learned holding value goes below zero"""
    out = _cruise(-1.0, alpha, drag, coast)
    assert max(q[0] for q in out) < 82 / 3.6
    assert abs(out[-1][0] - 60 / 3.6) < 5 / 3.6
    assert not any(t > ROLL_THROTTLE and b > 0 for _, t, b, _ in out)


def test_a_swinging_speed_reading_does_not_brake_the_car():
    """2026-12-30: the speed estimate swings by 1 m/s; 0.8 m/s too fast took the throttle to 0 and pressed L2 (17 % of the time),
    the car slowed by up to 1.9 m/s2 (here) without a reason, and the driving model carried the slowing on"""
    out = _cruise(0.0, swing=1.0)[int(20 / DT):]
    assert max(b for _, _, b, _ in out) < 0.03
    assert min(a for *_, a in out) > -1.2


def test_the_pedals_have_no_step():
    """at 60 km/h: a slightly different speed or request gives a slightly different pedal (L2 begins at 0.03, the game ignores less)"""
    def pedal(over, ask):
        tr = SpeedTracker()
        tr.i, tr.v_ref = 0.3, 16.7 - over
        thr, brk = tr.step(16.7, ask, 16.7, 1e-6)
        return thr - 2 * max(0.0, brk - 0.03)
    for ask in (-1.0, -0.6, -0.4, 0.0, 0.2):
        p = [pedal(k * 0.05 - 1.4, ask) for k in range(57)]
        assert max(abs(a - b) for a, b in zip(p, p[1:])) < 0.03, ask
    for over in (-0.5, 0.0, 0.7, 1.2):
        p = [pedal(over, k * 0.02 - 1.4) for k in range(80)]
        assert max(abs(a - b) for a, b in zip(p, p[1:])) < 0.03, over


def test_launch_with_an_overshooting_estimate_never_brakes():
    """closed loop: light car from rest, the measured speed overshoots the true one by up to 60 % in 3 s waves (chase camera)"""
    import math
    tr = SpeedTracker(throttle_max=0.5)
    v, te, brakes = 0.0, 0.0, 0
    for k in range(int(20 / DT)):
        meas = v * (1.0 + 0.6 * max(0.0, math.sin(2 * math.pi * k * DT / 3.0)))
        a = min(2.0, 0.6 * (60 / 3.6 - meas))
        thr, brk = tr.step(meas, a, meas, DT)
        brakes += brk > 0 and a > 0.3
        te += DT / (1.0 + DT) * (thr - te)
        v = max(0.0, v + (4.8 * te - 0.12 * v - 8.0 * brk) * DT)
    assert brakes == 0
    assert v > 40 / 3.6


def _game(v, r2, l2, per_l2=11.0, per_r2=6.0):
    """What the pedals do to a car below 32 km/h (m/s²), as measured on 2026-12-30 (D401-D407 and pulses on the airstrip, '97): with R2
    at 0.03 it slows by about 0.7, but only down to 9.8 km/h, and creeps on at that speed. L2 up to 0.02 does nothing. More L2, or R2
    released, and the game brakes by itself, the harder the slower; 1.5 + 11 x L2 where that is more"""
    if r2 > 0.022 and l2 < 0.025:
        push = -0.65 + per_r2 * (r2 - 0.03)
        return push if v > 2.7 else max(0.0, push)
    return -max(_own(v), 1.5 + per_l2 * l2 if l2 >= 0.025 else 0.0)


def _town_car(ask, v, seconds=12.0, per_l2=11.0, per_r2=6.0):
    """That car behind the tracker, 0.35 s delay, the speed seen 0.35 s late -> speeds, true accelerations, metres, pedals"""
    tr = SpeedTracker(throttle_max=0.8)
    tr.i, a, s, late, seen, out = 0.2, 0.0, 0.0, [(0.1, 0.0)] * 7, [v] * 7, []
    for k in range(int(seconds / DT)):
        sent = tr.step(seen[0], ask(k * DT, seen[0], s), seen[0], DT)
        late.append(sent)
        a += DT / (0.15 + DT) * (_game(v, *late.pop(0), per_l2, per_r2) - a)
        v = max(0.0, v + a * DT)
        s += v * DT
        seen = seen[1:] + [v]
        out.append((v, a, s, sent))
    return out


@pytest.mark.parametrize("ask", [-0.6, -1.0, -1.5, -2.5])
@pytest.mark.parametrize("v0", [2.7, 4.5, 7.0])
@pytest.mark.parametrize("per_l2,per_r2", [(11.0, 6.0), (8.0, 3.5)])
def test_in_town_the_car_stops_where_the_request_would_stop_it(ask, v0, per_l2, per_r2):
    """The game has nothing between rolling and a hard stop there, so a light request can only be met on average.
    D400: asked -0.6 to -1.1 at 18 km/h, stood 13 m before the line and was hit from behind.
    D407 (v0 2.7): asked -0.6 to -0.9 for 7 s, crept over the stop line at 9.8 km/h"""
    out = _town_car(lambda t, v, s: ask, v0, seconds=25.0, per_l2=per_l2, per_r2=per_r2)
    assert out[-1][0] == 0.0
    way, wanted = out[-1][2], v0 * v0 / (2.0 * -ask)
    assert wanted - 5.0 < way < wanted + 0.35 * v0 + 2.0  # it is told 0.35 s late


def test_in_town_the_car_stops_at_the_line():
    def ask(_, v, s):
        need = v * v / (2.0 * max(0.5, 25.0 - s))
        return -min(3.5, need) if need > 0.6 else 0.0
    out = _town_car(ask, 7.0, seconds=20.0)
    assert out[-1][0] == 0.0
    assert abs(25.0 - out[-1][2]) < 2.0


def test_a_speed_a_little_too_high_does_not_stop_a_car_that_is_asked_to_go_on():
    """releasing R2 at 10 km/h is an emergency stop: never for a request of 0 or more"""
    for v in (2.0, 2.7, 4.0, 7.0):
        for ask in (0.0, 0.2, 0.5):
            tr = SpeedTracker()
            tr.i, tr.v_ref = 0.15, v - 1.4
            thr, brk = tr.step(v, ask, v, DT)
            assert thr >= ROLL_THROTTLE and brk == 0.0, (v, ask)


def test_the_pedals_do_what_the_table_says():
    """no pedal value the game does not react to, and a request the game can follow exactly gets exactly that"""
    for v in (1.0, 2.7, 4.0, 7.0, 10.0, 16.0):
        for k in range(120):
            brake = Brake()
            for _ in range(40):
                r2, l2 = brake.step(0.05 * k, v, 0.01)
                assert l2 == 0.0 or l2 >= 0.03
                assert r2 in (0.0, ROLL_THROTTLE)
    for v in (7.0, 12.0, 20.0):
        for decel in (2.0, 3.0, 4.0, 6.0):
            if decel >= _own(v) and decel >= 1.83:
                assert 1.5 + 11.0 * Brake().step(decel, v, 0.01)[1] == pytest.approx(decel, abs=0.05)
        assert Brake().step(0.5, v, 0.01) == (ROLL_THROTTLE, 0.0)


@pytest.mark.parametrize("v", [1.5, 2.7, 4.0, 6.0])
@pytest.mark.parametrize("decel", [0.8, 1.4, 2.0])
def test_light_braking_is_pumped_and_right_on_average(v, decel):
    """The '97 on an airstrip, 2026-12-30: rolling 0.4 s and released 0.1 s, again and again, slowed it by 1.0 to 1.6 m/s²; the same
    pedals held give 0 or 4 to 6. Releases shorter than 0.1 s did nothing."""
    brake, dt = Brake(), 0.01
    roll = {1.5: 0.0, 2.7: 0.0, 4.0: 0.7, 6.0: 0.7}[v]
    out = [brake.step(decel, v, dt) for _ in range(1000)]
    slow = [_own(v) if r2 == 0.0 or l2 > 0.0 else roll for r2, l2 in out]
    assert sum(slow) / len(slow) == pytest.approx(decel, abs=0.15)
    released = "".join("x" if s > roll else " " for s in slow).split()
    assert len(released) >= (3 if decel - roll < 0.2 else 5)  # several short ones, not one long one
    assert all(len(x) >= RELEASE_S / dt - 1 for x in released[:-1])


def test_pumping_forgets_an_old_request():
    brake = Brake()
    for _ in range(12):
        brake.step(1.5, 3.0, 0.01)
    brake.reset()
    assert brake.step(0.0, 3.0, 0.01) == (ROLL_THROTTLE, 0.0)
    tracker = SpeedTracker()
    tracker.brake.owed = 1.0
    tracker.reset()
    assert tracker.brake.owed == 0.0


@pytest.mark.parametrize("asked, turn, most", [(-2.0, 0.8, 2.0), (-0.3, 1.4, 1.4)])
def test_slowing_for_a_turn_never_weakens_what_openpilot_asks(asked, turn, most):
    """The main loop: the tracker starts afresh every pass while the turn slows the car, so its own light braking never comes about."""
    mapper, tracker, v = ActuatorMapper(), SpeedTracker(), 4.0
    out = []
    for _ in range(1000):
        own = tracker.step(v, asked, v, 0.01)
        out.append(mapper.slow_at_least(turn, asked, v, own))
        tracker.reset()
    slow = [_own(v) if r2 == 0.0 or l2 > 0.0 else 0.7 for r2, l2 in out]
    assert sum(slow) / len(slow) == pytest.approx(most, abs=0.2)


def test_slowing_for_a_turn_without_a_plan():
    assert ActuatorMapper().slow_at_least(5.0, 0.0, 4.0) == ActuatorMapper().pedals(-5.0, 4.0)


def _creeping_car(r2: float, l2: float, v: float) -> float:
    """m/s² of the '97: with a trace of throttle it rolls down to 2.7 m/s and creeps on at that speed for ever; slower than that it
    comes back slowly (a release of 0.1 s every 0.7 s slows it by 0.2 to 0.7 m/s², without coming back that would be 0.7)."""
    if r2 < 0.015 and l2 < 0.02:
        return -self_stop(v)
    a = 6.0 * (r2 - ROLL_THROTTLE) - (roll_decel(v) if v >= 2.7 else -0.5 * (2.7 - v) / 2.7)
    return min(a, -(1.5 + 11.0 * l2)) if l2 >= 0.03 else a


@pytest.mark.parametrize("v0", [2.6, 4.0, 6.0])
@pytest.mark.parametrize("ask", [-0.25, -0.45])
def test_light_slowing_is_followed_below_30_kmh(v0, ask):
    """D411 (2026-12-30): asked for -0.3 to -0.5 at 9 km/h the car got R2 0.09, kept its speed for 2 s and stopped behind the line."""
    tracker = SpeedTracker()
    tracker.i = 0.13
    v, n = v0, 0
    lost = []
    while n < 200:
        r2, l2 = tracker.step(v, ask, v, 0.01)
        v = max(0.0, v + _creeping_car(r2, l2, v) * 0.01)
        n += 1
        lost.append(v0 - v)
    assert lost[-1] == pytest.approx(-ask * 2.0, abs=0.3)  # after 2 s, not only once it is 0.8 m/s behind the plan


def test_throttle_goes_out_without_a_step_down_to_creeping():
    for v in (2.0, 2.7, 3.0, 5.0, 7.9, 8.1):
        r2 = []
        for ask in (-0.02, -0.1, -0.2, -0.3, -0.4, -0.49):
            tracker = SpeedTracker()
            tracker.i = 0.2
            tracker.v_ref = v
            r2.append(tracker.step(v, ask, v, 0.0)[0])
        assert all(a >= b for a, b in zip(r2, r2[1:])), (v, r2)
        assert r2[-1] < 0.09, (v, r2)
