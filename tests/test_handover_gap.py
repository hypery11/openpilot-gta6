"""Between route following and openpilot somebody always drives (2026-12-19, D17: nobody did for 6.6 s at 27 km/h)."""
from types import SimpleNamespace

import pytest

from opbridge.loop.gates import GatesMixin
from opbridge.supervisor import SupervisorConfig
from opbridge.turnassist import TurnAssist, TurnConfig


def _car(since: float | None, on_foot: bool = False) -> SimpleNamespace:
    return SimpleNamespace(handover_t=since, on_foot=on_foot, sup=SupervisorConfig())


def test_openpilot_does_not_take_over_in_time():
    car = _car(100.0)
    assert not GatesMixin._handover_late(car, 100.5, 7.0, False, False)
    assert GatesMixin._handover_late(car, 101.1, 7.0, False, False)
    assert not GatesMixin._handover_late(car, 101.2, 7.0, False, False)  # reported once


@pytest.mark.parametrize(("v", "active", "human", "on_foot"), [
    (7.0, True, False, False),  # openpilot drives
    (7.0, False, True, False),  # the driver has the controller
    (0.2, False, False, False),  # standing
    (7.0, False, False, True),
])
def test_nothing_to_take_back(v, active, human, on_foot):
    car = _car(100.0, on_foot)
    assert not GatesMixin._handover_late(car, 100.2, v, active, human)
    assert car.handover_t is None
    assert not GatesMixin._handover_late(car, 105.0, 7.0, False, False)


def test_the_route_is_followed_again():
    ta = TurnAssist(TurnConfig())
    assert ta.start_crawl(0.0, "no lane here")
    for k in range(30):  # a lane is visible: hands over after lane_ok_s
        ta.update(0.1 * k, None, 0.0, 7.0, False, lane_ok=True)
    assert ta.phase == "cooldown" and not ta.manual
    assert ta.resume(3.0, "Calibrating camera pitch")
    assert ta.phase == "exit" and ta.manual and "Calibrating" in ta.last_event
    ta.update(3.1, None, 0.0, 7.0, False, lane_ok=True)
    assert ta.phase == "exit"  # the lane has to be visible for lane_ok_s again
    assert not ta.resume(3.2, "x")  # only right after a hand-over
