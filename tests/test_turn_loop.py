"""The car does what openpilot asks (opbridge/steerid.py TurnLoop)."""
import pytest

from opbridge.steerid import TurnLoop

V, DT = 16.0, 0.05
S_CURVES = ((20.0, 35.0, -0.003), (40.0, 55.0, 0.003), (60.0, 75.0, -0.003), (80.0, 95.0, 0.003))


def drive(pull=0.0, ratio=1.0, seconds=120.0, on=True, bends=(), bank=0.0, lag=16, model_speed=1.0, spike=()):
    """A driver model asks for 1/km per metre beside the middle (as measured in recorded drives). The car follows `lag` steps
    later, turns `ratio` times what was sent, `pull` (1/m) more to the right, and `bank` times the road's curve more.
    model_speed: the speed the model believes in / the real one. Returns the offset (m, right positive) at every step."""
    lp, sent, out, y, psi = TurnLoop(), [0.0] * lag, [], 0.0, 0.0
    for i in range(int(seconds / DT)):
        t = i * DT
        road = sum(k for a, b, k in bends if a <= t < b)
        ask = (road - 0.001 * y - 0.05 * psi) * model_speed  # its lateral acceleration, divided by v² by openpilot
        real = ratio * sent[-lag] + pull + bank * road
        seen = -real * V - (0.15 if any(a <= t < a + 0.8 for a in spike) else 0.0)
        lp.add(t, seen, V)
        sent.append(lp.curvature(t, ask, V, V, V * model_speed) if on else ask)
        psi += V * (real - road) * DT
        y += V * psi * DT
        out.append(y)
    return out, lp


@pytest.mark.parametrize("pull", [0.00035, -0.001])
def test_a_pull_to_one_side_no_longer_moves_the_car(pull):
    without, _ = drive(pull, on=False)
    assert abs(without[-1]) == pytest.approx(1000 * abs(pull), abs=0.05)  # only an offset makes openpilot ask for enough
    y, _ = drive(pull)
    assert max(map(abs, y[int(20 / DT):])) < 0.1 and abs(y[-1]) < 0.03


@pytest.mark.parametrize("ratio, lag", [(0.7, 16), (0.7, 20), (1.0, 12), (1.0, 20), (1.25, 16), (1.25, 20), (1.5, 12), (1.5, 16)])
def test_no_weaving_with_a_wrong_gain_or_delay(ratio, lag):
    y, _ = drive(0.00035, ratio=ratio, lag=lag, seconds=180.0, bends=S_CURVES)
    swing = lambda a: max(y[int(a / DT):int((a + 20) / DT)]) - min(y[int(a / DT):int((a + 20) / DT)])  # noqa: E731
    assert swing(120.0) < 0.2 and swing(160.0) < 0.1  # 25 s after the last curve, and dying out


def test_banked_curves_both_ways():
    """2026-12-25 (D312/D323): 20-30 % too much turning in curves of both directions."""
    plain, _ = drive(bends=S_CURVES, bank=0.3, on=False)
    y, _ = drive(bends=S_CURVES, bank=0.3)
    assert max(map(abs, y)) < 0.5 * max(map(abs, plain))


def test_good_steering_stays_good_through_curves():
    plain, _ = drive(bends=S_CURVES, on=False)
    y, _ = drive(bends=S_CURVES)
    assert max(map(abs, y)) < max(map(abs, plain)) + 0.05


@pytest.mark.parametrize("model_speed", [0.85, 1.2])
def test_the_speed_the_model_believes_in_is_the_one_that_counts(model_speed):
    """openpilot divides the lateral acceleration of the model by our speed squared. The model worked it out with the speed it
    sees itself: 85 recorded drives, asked acceleration / turn rate = 1.00x the speed of its own camera odometry."""
    plain, _ = drive(bends=S_CURVES, model_speed=model_speed, on=False)
    y, _ = drive(bends=S_CURVES, model_speed=model_speed)
    same, _ = drive(bends=S_CURVES)
    assert max(map(abs, y)) == pytest.approx(max(map(abs, same)), abs=0.02)
    assert max(map(abs, plain)) > max(map(abs, y)) + 0.2


def test_a_short_false_turn_reading_does_not_push_the_car():
    """2026-12-25 D333: a truck passing close made the camera odometry read a 0.13-0.16 rad/s right turn for 0.8 s."""
    y, _ = drive(spike=(20.0, 50.0))
    assert max(map(abs, y)) < 0.1


def test_learns_only_when_it_can_know():
    lp = TurnLoop()
    for i in range(400):  # slow
        lp.curvature(i * DT, 0.0, 5.0, 5.0, 5.0)
        lp.add(i * DT, -0.01, 5.0)
    assert lp.value == 0.0
    for i in range(400, 800):  # no yaw rate, or a collision
        lp.curvature(i * DT, 0.0, V, V, V)
        lp.add(i * DT, None if i % 2 else 1.5, V)
    assert lp.value == 0.0


def test_leaves_the_request_alone_at_low_speed_and_without_a_model_speed():
    lp = TurnLoop()
    assert lp.curvature(0.0, 0.05, 3.0, 3.0, 9.0) == pytest.approx(0.05)
    assert lp.curvature(0.1, 0.002, V, V, None) == pytest.approx(0.002)


def test_starts_again_after_openpilot_was_away():
    lp = TurnLoop()
    for i in range(400):
        lp.curvature(i * DT, 0.0, V, V, V)
        lp.add(i * DT, -0.01, V)
    assert lp.value > 0.01
    lp.curvature(400 * DT + 5.0, 0.0, V, V, V)
    assert lp.value == 0.0


def test_never_corrects_more_than_the_limit():
    lp = TurnLoop()
    for i in range(1000):
        lp.curvature(i * DT, 0.0, V, V, V)
        lp.add(i * DT, -0.07, V)
    assert 0.0 < lp.value <= lp.cfg.limit
