"""Slowing down with the throttle released must follow the request, not just exceed it (opbridge/actuators.py: SpeedTracker); 2026-12-19, D31."""
import pytest

from opbridge.actuators import FlowDoubt, SpeedTracker

DT = 0.05


def _slow(ask, uphill=0.0, v=13.0, seconds=6.0, hold=0.43):
    """Heavy car (2.4 m/s2 per throttle, coasting 1.2, 8 per L2, 0.5 s trigger lag) -> (mean deceleration after 1.5 s, trigger pairs)"""
    tr = SpeedTracker(throttle_max=0.8)
    tr.i, tr.v_ref, thr_eff, vs, out = hold, v, hold, [], []
    for _ in range(int(seconds / DT)):
        thr, brk = tr.step(v, ask, v, DT)
        thr_eff += DT / (0.5 + DT) * (thr - thr_eff)
        v = max(0.0, v + (max(-1.2, 2.4 * thr_eff - 0.079 * v) - 8.0 * brk - uphill) * DT)
        vs.append(v)
        out.append((thr, brk))
    k = int(1.5 / DT)
    return (vs[-1] - vs[k]) / ((len(vs) - 1 - k) * DT), out


@pytest.mark.parametrize("uphill", [0.0, 0.8])
def test_a_moderate_request_is_followed_not_exceeded(uphill):
    """Uphill the old version turned -0.6 into -2.2 and stood still on an empty ramp."""
    real, out = _slow(-0.6, uphill)
    assert -1.1 < real < -0.4
    assert not any(t > 0 and b > 0 for t, b in out)


def test_a_strong_request_gets_no_throttle_and_enough_brake():
    real, out = _slow(-2.0)
    assert real < -1.8
    assert all(t == 0.0 for t, _ in out[5:])


def test_no_brake_while_already_slower_than_the_reference():
    tr = SpeedTracker()
    tr.i, tr.v_ref = 0.4, 11.4
    thr, brk = tr.step(10.0, -1.3, 10.0, DT)
    assert brk == 0.0 and 0.0 < thr < 0.4
    tr.v_ref = 11.4
    assert tr.step(10.0, -1.6, 10.0, DT) == (0.0, 0.0)  # strong request: only the brake is released


def test_no_throttle_at_low_speed():
    """stopping a little early is fine, creeping into the junction is not"""
    tr = SpeedTracker()
    tr.i, tr.v_ref = 0.4, 6.0
    assert tr.step(4.5, -0.8, 4.5, DT) == (0.0, 0.0)


def test_faster_than_the_reference_still_brakes():
    tr = SpeedTracker()
    tr.i, tr.v_ref = 0.4, 8.0
    thr, brk = tr.step(10.0, -0.8, 10.0, DT)
    assert thr == 0.0 and brk > 0.0


def test_no_easing_off_while_the_speed_estimate_is_in_doubt():
    """dark road: the flow reads 0, the estimate sinks, the car does not (2026-12-20, D40)"""
    tr = SpeedTracker()
    tr.i, tr.v_ref = 0.4, 11.4
    thr, brk = tr.step(10.0, -1.3, 10.0, DT, v_sure=False)
    assert thr == 0.0 and brk > 0.0


def test_flow_doubt_starts_with_a_dropout_and_ends_soon_after():
    d = FlowDoubt()
    d.see(1.0, 11.0, 12.0)
    assert d.sure(1.0)
    d.see(2.0, 0.0, 12.0)
    assert not d.sure(2.4) and d.sure(2.6)
    d.see(4.0, None, 12.0)
    assert not d.sure(4.4)
    d.see(5.0, -9.0, 12.0)  # driving forward, the flow says backward
    assert not d.sure(5.4)
    d.see(6.0, 0.0, 1.0)  # standing: a flow of 0 is right
    d.see(6.0, 4.2, 7.0)  # real hard slow-down, the estimate trails the flow
    assert d.sure(6.0)


def test_ahead_of_the_reference_while_asked_to_accelerate_eases_off_without_l2():
    """2026-12-23 D156: the estimate overshot the true speed after the start and ran ahead of the reference (which rises only
    at the planned 2 m/s2); openpilot asked +2.0, the tracker pressed L2 0.05-0.11 (9.3 s in that drive)."""
    tr = SpeedTracker()
    tr.i, tr.v_ref = 0.25, 8.0
    thr, brk = tr.step(10.0, 2.0, 10.0, DT)
    assert brk == 0.0 and 0.0 < thr <= 0.3


def test_ahead_of_the_reference_at_a_mild_request_still_brakes():
    """holding speed downhill (request about 0): faster than the reference by more than brake_err still brakes"""
    tr = SpeedTracker()
    tr.i, tr.v_ref = 0.25, 8.0
    thr, brk = tr.step(10.0, 0.1, 10.0, DT)
    assert thr == 0.0 and brk > 0.0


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
