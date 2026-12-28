"""Ending the program while driving: brake to a stop and let go of L2 at standstill, held any longer it is reverse (2026-12-28)."""
from pathlib import Path

import pytest

from opbridge.supervisor import ParkStop, pedal_decel

ROOT = Path(__file__).resolve().parents[1]


def park(v0: float, seen=lambda v: v, estimate: float = 1.0, brake: float = 1.0, lag_s: float = 0.35):
    """A car at v0 (m/s) that brakes `brake` times as hard as the table and reverses when L2 stays on. Returns (speed when L2 is
    let go, seconds of reversing)."""
    p, v, t, back = ParkStop(), v0, 0.0, 0.0
    flow = seen(v)
    while not p.update(t, v0 * estimate, None if flow is None else abs(flow), 0.6):
        if t > lag_s:
            v -= -pedal_decel(0.0, 0.6) * brake * 0.05 if v > 0 else 2.0 * 0.05
            back += 0.05 * (v < -0.05)
        t += 0.05
        flow = seen(v)
        assert t < 7
    return v, back


@pytest.mark.parametrize("v0", [3.0, 8.0, 16.0, 25.0])
@pytest.mark.parametrize("brake", [0.7, 1.0, 1.3])
def test_measured_speed_lets_go_at_standstill(v0, brake):
    v, back = park(v0, brake=brake)
    assert v < 0.6 and back <= 0.1


@pytest.mark.parametrize("v0", [8.0, 16.0])
def test_without_a_measured_speed_the_known_effect_of_the_brake_counts(v0):
    v, back = park(v0, seen=lambda v: None)
    assert v < 2.5 and back <= 0.3


def test_one_false_zero_at_the_start_does_not_release_the_brake():
    n = iter([0.0, 0.0])
    v, _ = park(16.0, seen=lambda v: next(n, v))
    assert v < 0.6


def test_the_speed_is_still_measured_while_parking():
    """The threads that measure the speed end with `exit`; a request to end must only set `quit`."""
    src = (ROOT / "opbridge/run.py").read_text()
    assert src.count("br.quit.set()") == 2 and "br.exit.set()" not in src
    assert src.index("self._park()") < src.index("self.exit.set()")
