"""Handing over to route following when openpilot holds on where it sees no lane and the car gets nowhere (opbridge/supervisor.py NoProgress)."""
from opbridge.supervisor import NoProgress


def _run(rule, seconds, speed, holding=lambda t: True, ahead=lambda t: False, t0=0.0):
    """Feeds 20 Hz samples; returns the time of the first hand-over, or None."""
    for i in range(int(seconds * 20)):
        t = t0 + i / 20
        if rule.update(t, speed(t), holding(t), ahead(t)):
            return t
    return None


def test_creeping_without_a_lane_hands_over():
    # 2026-12-19: on the shoulder, 3 s standing and 1 s creeping at 6 km/h, for 75 s: the 6 s standstill rule never fired
    t = _run(NoProgress(), 60, lambda t: 1.7 if t % 4 > 3 else 0.0)
    assert t is not None and 19 < t < 22


def test_slow_but_steady_driving_is_progress():
    assert _run(NoProgress(), 120, lambda t: 2.0) is None


def test_seeing_a_lane_starts_the_wait_again():
    assert _run(NoProgress(), 120, lambda t: 0.0, holding=lambda t: t % 15 > 1) is None


def test_queueing_behind_a_car_is_not_being_stuck():
    assert _run(NoProgress(), 120, lambda t: 0.0, ahead=lambda t: t % 10 < 8) is None


def test_passing_trucks_and_phantom_cones_do_not_hide_it():
    # 2026-12-19 second live run: flashes of 0.1-1 s every few seconds restarted the wait each time, 50 s of creeping
    assert _run(NoProgress(), 60, lambda t: 0.0, ahead=lambda t: t % 10 < 1) is not None


def test_one_hand_over_per_wait():
    rule = NoProgress()
    t = _run(rule, 60, lambda t: 0.0)
    assert t is not None and not rule.update(t + 0.05, 0.0, True, False)
