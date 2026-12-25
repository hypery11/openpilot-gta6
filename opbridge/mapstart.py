"""Start with the game paused on its map (--start-from-map).

Loading the bridge and waiting for openpilot's first output takes about 12 s. With the game running the car stands in its lane
for that time, and a driver behind gets out and pulls the player from the car (four times on 2026-12-20). So: open the map
(pauses the game), start the bridge, and the bridge closes the map itself once openpilot has output."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class MapStart:
    """Feed update() from the main loop; it says what to send. state: wait -> press -> look -> done, or failed."""

    ready_s: float = 1.0  # openpilot's model has had output for this long
    engageable_s: float = 5.0  # ... and openpilot is ready to engage, or this much longer
    press_s: float = 0.15
    view_s: float = 1.0  # the driving view has been there this long: the model's memory is still full of the map
    again_s: float = 2.5  # the map did not close: press once more
    give_up_s: float = 90.0
    state: str = "wait"
    presses: int = 0
    _t0: float | None = None
    _model_since: float | None = None
    _view_since: float | None = None
    _press_t: float = 0.0

    @property
    def waiting(self) -> bool:
        return self.state not in ("done", "failed")

    def update(self, now: float, model_fresh: bool, engageable: bool, driving_view: bool | None) -> str:
        """driving_view: the player arrow of the minimap is readable (None = no picture yet). It never is on the map page: 0 of 128
        pictures of the map, all 34 of the driving view. Returns the button to hold: "" (none), "close" or "handbrake"."""
        self._t0 = now if self._t0 is None else self._t0
        self._model_since = (self._model_since or now) if model_fresh else None
        self._view_since = (self._view_since or now) if driving_view else None
        if not self.waiting:
            return ""
        if self._view_since is not None and (self.state == "look" or model_fresh):
            # The handbrake only in the driving view: on the map the same button sets a destination
            if now - self._view_since >= self.view_s:
                self.state = "done"
                return ""
            return "handbrake"
        if self.state == "wait":
            if now - self._t0 > self.give_up_s:
                self.state = "failed"
            elif (self._model_since is not None and driving_view is False and now - self._model_since >= self.ready_s
                  and (engageable or now - self._model_since >= self.ready_s + self.engageable_s)):
                self.state, self._press_t, self.presses = "press", now, 1
            return "close" if self.state == "press" else ""
        if self.state == "press":
            if now - self._press_t < self.press_s:
                return "close"
            self.state = "look"
            return ""
        if now - self._press_t > self.again_s:
            if self.presses >= 2:
                self.state = "failed"
                return ""
            self.state, self._press_t, self.presses = "press", now, self.presses + 1
            return "close"
        return ""
