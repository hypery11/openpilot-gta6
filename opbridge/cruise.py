"""openpilot cruise setpoint: emulates Honda's cruise buttons."""

from __future__ import annotations

from opendbc.car.honda.values import CruiseButtons


class CruiseSetter:
    """Move openpilot's cruise speed to the target with short RES/ACCEL and DECEL/SET presses (metric: 1 km/h per press)."""

    HOLD_TICKS = 8  # hold 80 ms, release 80 ms (< the 0.5 s long press)

    def __init__(self, target_kph: float | None) -> None:
        self.target = target_kph
        self.phase = 0

    def button(self, active: bool, v_cruise_kph: float) -> int:
        if self.target is None or not active or v_cruise_kph <= 0 or v_cruise_kph > 250:
            self.phase = 0
            return 0
        diff = self.target - v_cruise_kph
        if self.phase == 0 and abs(diff) < 0.5:
            return 0
        self.phase = (self.phase + 1) % (2 * self.HOLD_TICKS)
        if self.phase < self.HOLD_TICKS:
            return CruiseButtons.RES_ACCEL if diff > 0 else CruiseButtons.DECEL_SET
        return 0

