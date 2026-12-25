"""A wrong-side state built up while openpilot was not driving is dropped when it takes over (2026-12-24, D279: the yellow
hatch of a junction lay on our right during a left turn driven by route following; openpilot took over after the turn with
the double yellow on our left and latched at once). WrongWay.restart() forgets it; a real case shows again within hold_s."""
import pytest

from opbridge.wrongway import WrongWay, WrongWayConfig, YellowLine

V = 5.0  # m/s
DT = 0.1


def feed(ww, t0, seconds, y_m):
    """right-only (y < 0) or no line (y None) pictures; returns the first time the state is on, or None"""
    on = None
    for i in range(int(round(seconds / DT))):
        t = t0 + i * DT
        lines = [] if y_m is None else [YellowLine(y_m, 0.0, 300)]
        if ww.update(t, lines, V) and on is None:
            on = t
    return on


def test_d279_stale_state_is_dropped():
    ww = WrongWay()
    assert feed(ww, 0.0, 2.0, -3.5) is not None  # the junction hatch on our right during the turn
    feed(ww, 2.0, 3.0, None)  # no line for 3 s: still on (clearing needs clear_none_s with no line)
    assert ww.active
    ww.restart()  # openpilot takes over
    assert not ww.active
    assert feed(ww, 5.0, 5.0, None) is None  # stays off


def test_a_real_case_shows_again_within_hold():
    ww = WrongWay()
    feed(ww, 0.0, 2.0, -2.0)
    ww.restart()
    on = feed(ww, 2.0, 3.0, -2.0)  # still on the wrong side after the takeover
    assert on is not None and on - 2.0 == pytest.approx(WrongWayConfig().hold_s, abs=0.11)


def test_restart_resets_the_hold_timer():
    """right-only pictures from before the takeover do not count toward the new hold"""
    ww = WrongWay()
    feed(ww, 0.0, 1.0, -2.0)  # 1.0 s, not yet on (hold 1.2 s)
    assert not ww.active
    ww.restart()
    on = feed(ww, 1.0, 2.0, -2.0)
    assert on is not None and on - 1.0 == pytest.approx(WrongWayConfig().hold_s, abs=0.11)
