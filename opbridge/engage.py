#!/usr/bin/env python3
"""Engage switch: like tapping the stalk down twice to turn on driver assistance
in a production car. Physical controller (DualSense connected to the Mac):

  Create pressed twice (within 0.6 s) → turn on self-driving (openpilot
  takes over, including AEB, navigation turns, getting unstuck)
  Press twice again                    → turn off
  While on, braking, steering, or pressing another button (for over 0.25 s) → turn off immediately
  and hand back to the driver (production cars too: braking or turning the wheel disengages)
  Gas only → stays on: rpbridge adds the throttle on top of self-driving
  (speeds up; openpilot keeps steering, as openpilot itself does).
  Without TEL_GAS_OVERRIDE in telemetry (older bridge, --no-merge-gas)
  pressing the gas = full handback, so it still turns off

rpbridge intercepts the Create button (--intercept-buttons, default 0x2000):
it never reaches the PS5, so double-pressing has no effect in the game.
Controller state comes from rpbridge telemetry (human = raw physical controller state, before arbitration).
"""

from __future__ import annotations

from dataclasses import dataclass

from opgta6 import protocol as P

BUTTONS = {"create": P.BTN_SHARE, "down": P.BTN_DPAD_DOWN, "touchpad": P.BTN_TOUCHPAD, "l3": P.BTN_L3}


@dataclass
class EngageConfig:
    arm_button: int = P.BTN_SHARE
    double_s: float = 0.6  # max gap between the two presses
    override_s: float = 0.25  # driver input (sticks, triggers, other buttons) held this long → turn off


class EngageSwitch:
    def __init__(self, cfg: EngageConfig | None = None) -> None:
        self.cfg = cfg or EngageConfig()
        self.armed = False
        self.last_event = ""
        self._prev = False
        self._t_press: float | None = None
        self._ov_since: float | None = None

    def update(self, now: float, human: P.Pad | None, gas_merged: bool = False) -> str | None:
        """One physical controller state → "engage" / "disengage" / None (no change). No controller data → no change.
        gas_merged: the bridge is adding this throttle on top of self-driving
        (telemetry TEL_GAS_OVERRIDE) → the gas does not count as a takeover."""
        if human is None:
            return None
        c = self.cfg
        ev = None
        pressed = bool(human.buttons & c.arm_button)
        if pressed and not self._prev:  # moment of press
            if self._t_press is not None and now - self._t_press <= c.double_s:
                self.armed = not self.armed
                ev = "engage" if self.armed else "disengage"
                self.last_event = "double-press: " + ("engaged" if self.armed else "disengaged")
                self._t_press = None
            else:
                self._t_press = now
        self._prev = pressed
        if self.armed and ev is None:
            other = P.Pad(human.buttons & ~c.arm_button, human.lx, human.ly, human.rx, human.ry, human.l2,
                          0 if gas_merged else human.r2)
            if other.human_active():
                if self._ov_since is None:
                    self._ov_since = now
                elif now - self._ov_since >= c.override_s:
                    self.armed = False
                    ev = "disengage"
                    what = "brake" if human.l2 > P.OVERRIDE_TRIGGER else "steering" if abs(human.lx) > P.OVERRIDE_STICK_X \
                        else "throttle" if human.r2 > P.OVERRIDE_TRIGGER else "controller input"
                    self.last_event = f"driver override ({what}): disengaged"
            else:
                self._ov_since = None
        else:
            self._ov_since = None
        return ev
