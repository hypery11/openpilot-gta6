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
