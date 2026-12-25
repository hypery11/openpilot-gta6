"""Route following hands over to openpilot only while the minimap arrow shows that the camera is behind the car."""
from types import SimpleNamespace

import pytest

from opbridge.loop.gates import GatesMixin


def _car(read_s_ago: float, deg: float, sim: bool = False) -> SimpleNamespace:
    return SimpleNamespace(profile=SimpleNamespace(sim=sim), hud_seen_t=100.0 - read_s_ago, arrow_deg=deg)


@pytest.mark.parametrize(("read_s_ago", "deg", "ok"), [
    (0.1, 2.0, True),
    (0.8, 2.0, True),  # one or two blurred pictures do not matter
    (5.0, 2.0, False),  # D13: unreadable for 5 s; the last reading says nothing about now
    (0.1, -22.0, False),  # D13: what the arrow really showed
    (0.1, 178.0, False),
])
def test_unreadable_or_turned_arrow_blocks_the_handover(read_s_ago, deg, ok):
    assert GatesMixin._cam_behind(_car(read_s_ago, deg), 100.0, 10.0) is ok


def test_the_simulator_has_no_minimap():
    assert GatesMixin._cam_behind(_car(1e9, 0.0, sim=True), 100.0, 10.0)
