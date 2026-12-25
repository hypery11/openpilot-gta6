"""Too few pictures for openpilot = the computer is too busy (opbridge/picrate.py; 2026-12-20, D84)."""
from opbridge.picrate import PictureRate


def run(p, rates, t0=0.0, dt=0.01, frames=0):
    """rates: (seconds, pictures a second). Returns (time, slow) at every change and the last frame count."""
    t, f, acc, changes = t0, frames, 0.0, []
    for secs, hz in rates:
        end = t + secs
        while t < end:
            acc += hz * dt
            f += int(acc)
            acc -= int(acc)
            if p.update(t, f):
                changes.append((round(t, 1), p.slow))
            t += dt
    return changes, f


def test_normal_rate_never_stops():
    p = PictureRate()
    assert run(p, [(120, 17.5)])[0] == []


def test_d84_rate_stops_after_about_eleven_seconds():
    p = PictureRate()
    changes, _ = run(p, [(30, 9.0)])
    assert len(changes) == 1 and changes[0][1] is True and 10.5 <= changes[0][0] <= 12.0  # 3 s start + 8 s window
    assert p.hz is not None and 8.0 < p.hz < 10.0


def test_back_to_normal_once_the_last_ten_seconds_keep_up():
    p = PictureRate()
    changes, _ = run(p, [(20, 6.0), (20, 18.0)])
    assert [s for _, s in changes] == [True, False]
    assert 25.0 < changes[1][0] < 31.0  # the window has to fill with good seconds first


def test_between_the_two_rates_keeps_the_state():
    p = PictureRate()
    assert run(p, [(30, 14.0)])[0] == []  # 14 is not slow from normal
    p = PictureRate()
    changes, _ = run(p, [(20, 8.0), (30, 14.0)])
    assert [s for _, s in changes] == [True]  # ...and not good enough to come back


def test_openpilot_still_starting_does_not_count():
    """No picture sent for 20 s (openpilot loads its model), then the normal rate."""
    p = PictureRate()
    assert run(p, [(20, 0.0), (60, 17.5)])[0] == []


def test_uneven_first_seconds_do_not_count():
    """D34: 11 pictures in the first second, 2.4 s without one, then the normal rate."""
    p = PictureRate()
    changes, f = run(p, [(1.0, 11.0), (2.4, 0.0), (40, 15.5)])
    assert changes == []


def test_a_short_dip_does_not_stop():
    p = PictureRate()
    assert run(p, [(20, 17.5), (2, 0.0), (20, 17.5)])[0] == []


def test_switched_off():
    p = PictureRate(enabled=False)
    assert run(p, [(30, 5.0)])[0] == [] and not p.slow
