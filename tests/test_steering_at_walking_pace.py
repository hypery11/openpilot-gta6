"""openpilot must be able to steer when the car moves off or crawls through a junction. Until 2026-12-19 the stick stayed at exactly 0
below 4 m/s (14 km/h) and was weakened up to 6 m/s, so the car went straight on whatever the model wanted (100 % of 7,000 samples)."""
import inspect

import opbridge.cli as cli
from opbridge.actuators import ActuatorConfig, ActuatorMapper


def _default_gate():
    src = inspect.getsource(cli)
    line = next(x for x in src.splitlines() if '"--lat-min-speed"' in x)
    return float(line.split("default=")[1].split(",")[0])


def _stick(v, curvature=0.015):
    m = ActuatorMapper(ActuatorConfig(stick_slew_per_s=1000.0, lat_min_speed=_default_gate(), lat_blend_mps=2.0))
    return m.steer(curvature, v, 0.01)


def test_default_steers_at_walking_pace():
    free = ActuatorMapper(ActuatorConfig(stick_slew_per_s=1000.0)).steer(0.015, 3.0, 0.01)
    assert free > 0
    for v in (2.0, 3.0, 4.0, 5.0):
        assert _stick(v) > 0, v
    assert abs(_stick(3.0) - free) < 1e-6  # full command from 2 m/s on


def test_no_steering_at_standstill():
    assert _stick(0.0) == 0.0
    assert _stick(0.5) < 0.5 * _stick(3.0)  # still weak just after moving off: the speed estimate is poor there
