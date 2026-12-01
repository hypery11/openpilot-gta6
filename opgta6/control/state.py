"""Driving state machine (modeled on openpilot selfdrived/state.py) and degradation ladder.

States:
  DISABLED       no autopilot commands are output (the bridge passes human input through)
  ENABLED        both lateral and longitudinal are controlled by the autopilot
  OVERRIDING     a human is operating (the bridge reports an override) -> the autopilot yields, returns to ENABLED on release
  SOFT_DISABLING perception or connection problem -> gentle braking to a stop, DISABLED after at most soft_disable_s seconds
Rules:
  - human presses L2 (brake) above the threshold -> straight to DISABLED (as in openpilot: brake disengages)
  - human steers or presses the throttle -> OVERRIDING
  - perception frame age > stale_lift_s: lift the throttle; > stale_brake_s: SOFT_DISABLING; > stale_off_s: DISABLED
  - bridge telemetry gap > bridge_timeout_s -> DISABLED
"""

from __future__ import annotations

import enum
from dataclasses import dataclass, field

from ..protocol import OVERRIDE_TRIGGER, Telemetry


class State(enum.Enum):
    DISABLED = "disabled"
    ENABLED = "enabled"
    OVERRIDING = "overriding"
    SOFT_DISABLING = "softDisabling"


@dataclass
class SafetyConfig:
    stale_lift_s: float = 0.25
    stale_brake_s: float = 0.75
    stale_off_s: float = 3.0
    soft_disable_s: float = 3.0
    soft_decel: float = 1.8  # m/s²
    bridge_timeout_s: float = 0.5
    human_brake_disengage: int = 25  # L2 > 25/255 -> disengage
    min_confidence: float = 0.2


@dataclass
class EngagementOutput:
    state: State
    lat_active: bool
    long_active: bool
    lift_throttle: bool = False
    soft_brake: bool = False
    alerts: list[str] = field(default_factory=list)


class Engagement:
    def __init__(self, cfg: SafetyConfig | None = None) -> None:
        self.cfg = cfg or SafetyConfig()
        self.state = State.DISABLED
        self.soft_t0 = 0.0
        self.last_reason = ""
        self._engage_req = False
        self._disengage_req = False

    def request_engage(self) -> None:
        self._engage_req = True

    def request_disengage(self, reason: str = "user disengaged") -> None:
        self._disengage_req = True
        self.last_reason = reason

    def toggle(self) -> None:
        if self.state == State.DISABLED:
            self.request_engage()
        else:
            self.request_disengage()

    def update(
        self,
        t: float,
        *,
        frame_age_s: float,
        plan_valid: bool,
        plan_confidence: float,
        telem: Telemetry | None,
        telem_age_s: float,
    ) -> EngagementOutput:
        c = self.cfg
        alerts: list[str] = []
        bridge_ok = telem is not None and telem_age_s < c.bridge_timeout_s and telem.session
        human = telem.human if telem is not None else None
        human_brake = human is not None and human.l2 > c.human_brake_disengage
        override = telem is not None and telem.override

        if self._disengage_req:
            self._disengage_req = False
            self._engage_req = False
            self.state = State.DISABLED
        if self._engage_req:
            self._engage_req = False
            if self.state == State.DISABLED:
                if not bridge_ok:
                    alerts.append("Cannot engage: bridge not connected")
                elif frame_age_s > c.stale_lift_s:
                    alerts.append("Cannot engage: no new frames")
                elif not plan_valid or plan_confidence < c.min_confidence:
                    alerts.append("Cannot engage: perception unavailable")
                elif human_brake:
                    alerts.append("Cannot engage: brake pressed")
                else:
                    self.state = State.ENABLED
                    self.last_reason = ""

        if self.state != State.DISABLED:
            if not bridge_ok:
                self._disable("bridge disconnected")
            elif human_brake:
                self._disable("driver braked")
            elif frame_age_s > c.stale_off_s:
                self._disable("video lost")
            elif self.state == State.SOFT_DISABLING:
                if t - self.soft_t0 > c.soft_disable_s:
                    self._disable("soft disable complete")
                elif frame_age_s < c.stale_lift_s and plan_valid and plan_confidence >= c.min_confidence:
                    self.state = State.ENABLED  # perception recovered
            elif frame_age_s > c.stale_brake_s or not plan_valid:
                self.state = State.SOFT_DISABLING
                self.soft_t0 = t
                alerts.append("Perception lost: braking gently")
            elif override:
                self.state = State.OVERRIDING
            elif self.state == State.OVERRIDING:
                self.state = State.ENABLED

        lift = self.state in (State.ENABLED, State.OVERRIDING) and frame_age_s > c.stale_lift_s
        if lift:
            alerts.append("Frames delayed: lifting throttle")
        if override and self.state == State.OVERRIDING:
            alerts.append("Driver override")
        if self.state == State.DISABLED and self.last_reason:
            alerts.append(f"Disengaged: {self.last_reason}")
        active = self.state in (State.ENABLED, State.SOFT_DISABLING)
        return EngagementOutput(
            state=self.state,
            lat_active=active,
            long_active=active,
            lift_throttle=lift,
            soft_brake=self.state == State.SOFT_DISABLING,
            alerts=alerts,
        )

    def _disable(self, reason: str) -> None:
        self.state = State.DISABLED
        self.last_reason = reason


def human_pedal_active(telem: Telemetry | None) -> bool:
    return telem is not None and (telem.human.l2 > OVERRIDE_TRIGGER or telem.human.r2 > OVERRIDE_TRIGGER)
