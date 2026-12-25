"""Too few pictures for openpilot: other programs use the computer.

openpilot normally gets 17-18 pictures a second from the bridge. 2026-12-20, D84: other jobs used all cores, openpilot got
2-10 a second for 6 minutes and drove on pictures up to half a second old; nobody noticed until the evaluation. The test
scripts stop such drives since then (scratch/op10/pace.py); a player had no such check. Same numbers here: fewer than 13 a
second over the last 10 s.
Back to normal when the last 10 s reach 15 a second (a little above, so it does not flicker at the edge).
150 drive logs of 11-19 to 12-20: D84 stops after 9 s; D13 (12 a second for 10 s, standing at a light) too; D34 stopped once
from its first seconds (2.4 s without a picture while starting): the window begins START_S after the first picture now."""
from __future__ import annotations

from collections import deque

MIN_HZ = 13.0  # pictures a second; below this over WINDOW_S the computer is too slow
OK_HZ = 15.0  # back to normal at this rate
WINDOW_S = 10.0
MIN_SPAN_S = 8.0  # judge only once the samples cover this long (pace.slow: 11 status lines, at least 8 s)
SAMPLE_S = 0.5
START_S = 3.0  # after the first picture: the first seconds are uneven


class PictureRate:
    """update(now, frames sent so far) every loop; True when `slow` changed. `hz` = pictures a second over the window."""

    def __init__(self, enabled: bool = True) -> None:
        self.enabled = enabled
        self.samples: deque[tuple[float, int]] = deque()
        self.slow = False
        self.hz: float | None = None
        self.first_t: float | None = None  # first picture sent

    def update(self, now: float, frames: int) -> bool:
        if not self.enabled:
            return False
        if self.samples and now - self.samples[-1][0] < SAMPLE_S:
            return False
        if self.samples and frames < self.samples[-1][1]:
            self.samples.clear()  # the counter started again
            self.first_t = None
        if frames > 0 and self.first_t is None:
            self.first_t = now
        if self.first_t is None or now - self.first_t < START_S:
            return False  # openpilot is still starting
        self.samples.append((now, frames))
        while now - self.samples[0][0] > WINDOW_S:
            self.samples.popleft()
        t0, f0 = self.samples[0]
        if now - t0 < MIN_SPAN_S:
            return False
        self.hz = (frames - f0) / (now - t0)
        was = self.slow
        self.slow = self.hz < (OK_HZ if was else MIN_HZ)
        return self.slow != was
