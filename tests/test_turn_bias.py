"""Constant steering error to one side (opbridge/steerid.py TurnBias)."""
import pytest

from dataclasses import replace

from opbridge.steerid import TurnBias, TurnBiasConfig

V, DT = 16.0, 0.05
S_CURVES = ((20.0, 35.0, -0.003), (40.0, 55.0, 0.003), (60.0, 75.0, -0.003), (80.0, 95.0, 0.003))


def drive(bias, ratio=1.0, seconds=120.0, on=True, bend=None, bends=(), bank=0.0, cfg=None):
    """A driver model asks for 1/km per metre beside the middle, the car follows 1 s later and turns `bias` too much
    (and `bank` times the road's curvature more, as on a banked road). Returns the offset from the middle (m, right
    positive) at every step and the learner."""
    tb, sent, out, y, psi = TurnBias(cfg), [0.0] * 20, [], 0.0, 0.0
    bends = ((bend,) if bend else ()) + tuple(bends)
    for i in range(int(seconds / DT)):
        t = i * DT
        road = sum(k for a, b, k in bends if a <= t < b)
        ask = road - 0.001 * y - 0.05 * psi
        real = ratio * sent[-20] + bias + bank * road
        tb.add(t, ask, -real * V, V)
        sent.append(ask - (tb.correction(V, ask) if on else 0.0))
        psi += V * (real - road) * DT
        y += V * psi * DT
        out.append(y)
    return out, tb


@pytest.mark.parametrize("bias", [0.00035, -0.00035])
def test_car_that_pulls_to_one_side_gets_back_to_the_middle(bias):
    without, _ = drive(bias, on=False)
    assert abs(without[-1]) == pytest.approx(0.35, abs=0.05)  # this is what D60 looked like
    y, tb = drive(bias)
    assert abs(y[-1]) < 0.05
    assert tb.value == pytest.approx(bias, rel=0.1)


def test_no_weaving_even_when_the_gain_is_wrong_too():
    y, _ = drive(0.00035, ratio=1.5, seconds=180.0)
    late = y[int(90 / DT):]
    assert max(late) - min(late) < 0.15


def test_good_steering_stays_good_through_a_bend():
    plain, _ = drive(0.0, bend=(40.0, 55.0, 0.002), on=False)
    y, tb = drive(0.0, bend=(40.0, 55.0, 0.002))
    assert max(map(abs, y)) < max(map(abs, plain)) + 0.15
    assert abs(tb.value) < 0.0002


def test_learns_only_when_it_can_know():
    tb = TurnBias()
    for i in range(400):  # slow
        tb.add(i * DT, 0.0, -0.01, 5.0)
    assert tb.value == 0.0
    for i in range(400, 800):  # no yaw rate, or a collision
        tb.add(i * DT, 0.0, None if i % 2 else 1.5, V)
    assert tb.value == 0.0
    for i in range(800, 4000):
        tb.add(i * DT, 0.0, -0.1, V)
    assert tb.value == tb.cfg.limit
    assert tb.correction(3.0) == 0.0 and tb.correction(6.0) == pytest.approx(tb.cfg.limit / 2) and tb.correction(V) == tb.cfg.limit


def test_starts_again_after_openpilot_was_away():
    tb = TurnBias()
    for i in range(1000):
        tb.add(i * DT, 0.0, -0.005, V)
    assert tb.value > 0.0002
    tb.add(1000 * DT + 5.0, 0.0, -0.005, V)
    assert tb.value == 0.0


OFF = replace(TurnBiasConfig(), curve_tau_s=0.0)


def test_banked_curves_both_ways_need_the_curve_share():
    """2026-12-25 (D312/D323): 20-30 % too much turning in curves of BOTH directions; the constant part alone pushes the
    wrong way after each change of direction."""
    plain, _ = drive(0.0, bends=S_CURVES, bank=0.3, cfg=OFF)
    y, tb = drive(0.0, bends=S_CURVES, bank=0.3)
    rms = lambda x: (sum(v * v for v in x) / len(x)) ** 0.5  # noqa: E731
    assert rms(y) < 0.8 * rms(plain)
    assert 0.05 < tb.gain <= tb.cfg.curve_limit


def test_curve_share_stays_near_zero_when_the_car_does_what_it_is_asked():
    y, tb = drive(0.0, bends=S_CURVES)
    plain, _ = drive(0.0, bends=S_CURVES, cfg=OFF)
    assert abs(tb.gain) < 0.1
    assert max(map(abs, y)) < max(map(abs, plain)) + 0.15


def test_curve_share_does_not_weave_with_a_wrong_gain():
    y, tb = drive(0.00035, ratio=1.5, seconds=180.0, bends=S_CURVES)
    plain, _ = drive(0.00035, ratio=1.5, seconds=180.0, bends=S_CURVES, cfg=OFF)
    late, late_plain = y[int(120 / DT):], plain[int(120 / DT):]  # 25 s after the last curve
    assert max(late) - min(late) < 0.15
    assert max(late_plain) - min(late_plain) > 0.5  # without it this loop goes on swinging
    assert tb.gain == tb.cfg.curve_limit  # takes what it may of the 50 % too much


def test_curve_share_learns_only_in_curves_and_fades_with_speed():
    tb = TurnBias()
    for i in range(2000):  # straight road, pulls to one side: only the constant part
        tb.add(i * DT, 0.0, -0.005, V)
    assert tb.gain == 0.0 and tb.value > 0.0
    tb.reset()
    for i in range(2000):  # 2/km asked, 2.6/km turned
        tb.add(i * DT, 0.002, -0.0026 * V, V)
    assert tb.gain == tb.cfg.curve_limit
    assert tb.correction(3.0, 0.002) == 0.0
    assert tb.correction(V, 0.002) == tb.value + tb.cfg.curve_limit * 0.002
    tb.add(2000 * DT + 5.0, 0.0, 0.0, V)
    assert tb.gain == 0.0


def test_a_short_false_turn_reading_does_not_fill_the_correction():
    """2026-12-25 D333: a truck passing close made the camera odometry read a 0.13-0.16 rad/s right turn for 0.8 s at
    30 km/h while the car went straight; the correction filled to its limit in 0.5 s and pushed the car onto the line."""
    tb, v = TurnBias(), 8.4
    for i in range(int(4.0 / DT)):  # straight, as asked
        tb.add(i * DT, 0.0, 0.0, v)
    for i in range(int(0.8 / DT)):  # the false reading
        tb.add(4.0 + i * DT, 0.0, -0.15 if i % 4 else -0.07, v)
    assert abs(tb.value) < 0.0002  # was at the limit, 0.0008


def test_moderate_errors_still_count_in_full_up_to_the_clip():
    tb, v = TurnBias(), V
    for i in range(int(10.0 / DT)):
        tb.add(i * DT, 0.0, -0.002 * v, v)  # turns 2 /km right of what was asked, steadily
    assert tb.value > 0.0007  # nearly at the limit after 10 s, as before
