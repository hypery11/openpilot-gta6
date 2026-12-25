#!/usr/bin/env python3
"""Online chase-camera pitch calibration for the virtual camera: drive the road slope the model sees to zero
(pure logic; sampling conditions and applying the result live in run.py).

When the assumed chase-camera pitch is wrong, the reprojected ground is tilted and the model sees an uphill or downhill:
assumed pitch too large → slope > 0 (simulator: +1° → +0.45°; GTA recordings: 0.5–1.3° per °), too small → < 0; correct ≈ 0.
- Standing still the scene doesn't change and the signal is steadiest: 2 s window, correction = −slope (at most 1° per
  step), so large errors are fixed before pulling away;
- While moving the road itself undulates (GTA replay: ±0.6° between windows): 4 s window, correction = −0.6 × slope (at
  most 0.3° per step), following only the long-term trend;
- |slope| < 0.15° counts as converged.

**Only valid while the error is small** (measured 2026-11-20): when the character walks or rides a bus the view is not the
chase camera, yet calibration kept correcting, from 6.5° all the way to the 14° limit. After getting into a sedan (actual
≈ 5.5°), with an 8° error the far part of the frame is all sky and buildings, the model saw an uphill instead (slope
−2 to −6°), and calibration kept pushing up and got stuck at the limit. Result: the model lost the lanes (disengaged after
2.5 s), and AEB, using the same pitch, put a car 20 m away at 5.7 m and kept braking. Therefore:
- sample only while "the player is in a car and the camera is behind it" (run.py decides; otherwise drop());
- on a car change (getting back in) reset() to the starting pitch and recalibrate;
- stay within max_dev_deg of the starting pitch (GTA cars measured 5.4–7.4°, start 6.5°).
- once openpilot has driven, correct only while moving. At a standstill the slope of the road ahead never averages out and is
  taken for a camera error again every 2 s. 2026-12-20, 40 drives: all 13 with corrections at a standstill went up (+10.8° in
  sum, nothing down). D84 stood 115 s before a rise: 7.0° → 9.5°, and openpilot's confidence in the lane lines there was 0.2
  instead of 0.65 with the right pitch.
- before openpilot has driven, a standing slope below 1° is taken as close enough (still_ok_deg). The same bias as above:
  2026-12-23, 118 live drives: 82 standing corrections up, 4 down; of 58 standing slopes before the first drive only one reached
  1° (D102). Calibrated standing, the pitch at engaging was 0.10° too high (median, vs. the pitch after 30 s of driving), the
  untouched 6.5° start 0.12° too low, but the wait was 11.8 s instead of 5.8 s (D131: 18 s standing in a lane, 6.5 → 8.08°,
  then corrected back down while driving). The moving calibration takes care of the rest.
- before openpilot has driven, standing corrections stay within still_max_dev_deg of the starting pitch; reaching that bound
  counts as settled (no 30 s wait). 2026-12-23, D176: a standing slope of -1.45 to -1.80 deg (junction ahead, red light) took
  three 1 deg steps, 6.5 -> 9.5 deg (the 3 deg limit), the gate waited 30 s, and the moving calibration needed until about
  100 s to come back to 7.1 (AEB measured a truck with 9.2). 171 live drives: 7 standing changes of 0.9 deg or more before
  moving off; against the pitch after 60-120 s of driving 4 got better, 3 worse (D176: error 2.41 deg, untouched start
  -0.59). With a 1 deg bound every one of the 7 is as good or better (D176: 0.41).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class AutoPitchConfig:
    max_dev_deg: float = 3.0  # max deviation from the starting pitch
    lo_deg: float = 3.0
    hi_deg: float = 14.0
    ok_deg: float = 0.15  # |slope| below this = converged
    still_ok_deg: float = 1.0  # standing (before openpilot has driven): |slope| below this = converged, no correction
    still_max_dev_deg: float = 1.0  # standing (before openpilot has driven): at most this far from the starting pitch
    # standing still: window s, min samples, gain, max step (deg)
    still: tuple[float, int, float, float] = (2.0, 20, 1.0, 1.0)
    moving: tuple[float, int, float, float] = (4.0, 40, 0.6, 0.3)  # moving


class AutoPitch:
    def __init__(self, p0: float, cfg: AutoPitchConfig | None = None) -> None:
        self.cfg = cfg or AutoPitchConfig()
        c = self.cfg
        self.p0 = float(p0)
        self.lo = max(c.lo_deg, self.p0 - c.max_dev_deg)
        self.hi = min(c.hi_deg, self.p0 + c.max_dev_deg)
        self.reset()

    def reset(self) -> None:
        """Recalibrate (car change): clear samples and state. The caller restores the pitch itself to p0."""
        self.slopes: list[float] = []
        self.state = "unknown"  # unknown/correcting/converged
        self.still = True
        self.t0 = 0.0
        # time of the first sample: calibration blocks engagement for at most 30 s (run.py _pitch_block)
        self.first_t: float | None = None
        self.driven = False  # openpilot has driven along a lane it saw since the calibration began (run.py): nothing to wait for
        self.step_t = -1e9
        self.gave_up = False
        self.last_slope: float | None = None
        self.at_limit = False

    def drop(self) -> None:
        """Sampling conditions not met (not in a car, camera not behind it): discard the partly filled window."""
        self.slopes = []

    def add(self, now: float, slope: float, still: bool, pitch: float) -> float | None:
        """One slope sample (deg) → the pitch to switch to; None = no change. pitch = current chase-camera pitch."""
        if still and self.driven:
            self.slopes = []
            return None
        if not self.slopes or still != self.still:
            self.slopes, self.t0, self.still = [], now, still  # switched between still and moving: start over
        self.slopes.append(float(slope))
        if self.first_t is None:
            self.first_t = now
        win, n_min, gain, lim = self.cfg.still if still else self.cfg.moving
        if now - self.t0 < win or len(self.slopes) < n_min:
            return None
        s = float(np.median(self.slopes))
        self.slopes = []
        self.last_slope = s
        if abs(s) < (self.cfg.still_ok_deg if still else self.cfg.ok_deg):
            self.state = "converged"
            self.at_limit = False
            return None
        want = pitch - max(-lim, min(lim, gain * s))
        lo, hi = self.lo, self.hi
        if still:  # only before openpilot has driven (see the top of add)
            lo, hi = max(lo, self.p0 - self.cfg.still_max_dev_deg), min(hi, self.p0 + self.cfg.still_max_dev_deg)
        new = min(hi, max(lo, want))
        self.at_limit = new != want
        if still and self.at_limit and abs(new - pitch) <= 1e-6:
            self.state = "converged"  # as far as standing may go (D176): the moving calibration does the rest
            return None
        self.state = "correcting"
        self.step_t = now
        return new if abs(new - pitch) > 1e-6 else None
