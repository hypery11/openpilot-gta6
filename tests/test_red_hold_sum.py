"""The time limit of RedHold counts the whole stop, not only the time since the last short release (opbridge/supervisor.py)."""
from opbridge.supervisor import RedHold


def _stand(h, t0, seconds, accel=0.0, v=0.0):
    """Seconds held while a red lamp stays in sight, 20 times a second; returns (held, end time)."""
    n = 0
    for i in range(int(seconds * 20)):
        t = t0 + i * 0.05
        n += h.update(t, v, True, accel < 0.25, accel, t, False)
    return n * 0.05, t0 + seconds


def _driven():
    h = RedHold()
    h.update(99.0, 5.0, True, False, 0.0, -1e9, False)
    return h


def test_a_short_release_does_not_start_the_limit_again():
    """2026-12-20, D84: 49 s + 60 s before lamps on far towers"""
    h = _driven()
    a, t = _stand(h, 100.0, 49)
    _, t = _stand(h, t, 2, accel=0.4)  # the model wants to go for a moment, the car does not get away
    assert not h.holding
    b, t = _stand(h, t, 40)
    assert h.given_up and 58 < a + b < 63


def test_the_next_light_gets_the_full_time():
    h = _driven()
    _, t = _stand(h, 100.0, 50)
    _, t = _stand(h, t, 5, accel=1.0, v=5.0)
    held, _ = _stand(h, t, 50)
    assert held > 49 and not h.given_up


def test_rolling_before_our_first_throttle_is_not_driving():
    """2027-01-02, D433: the car rolled out at up to 10 km/h before openpilot had it. It counted as driven: 60 s instead of 35, no look for a junction on the minimap
    (there was none for 250 m), no count of the vehicles that drove past."""
    h = RedHold()
    h.update(99.0, 2.7, False, False, 0.0, -1e9, False, ours=False)
    assert not h.driven
    held, _ = _stand(h, 100.0, 90)
    assert 34 < held < 36
    h.update(200.0, 5.0, True, False, 0.0, -1e9, False, ours=True)
    assert h.driven
