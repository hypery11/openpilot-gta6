"""How high the chase camera is behind this vehicle, from the lane width openpilot sees.

GTA6 puts the chase camera higher behind a tall vehicle (small car about 2.5 m, lifted pickup 4.1 m), opbridge calculates with one
height. Behind the pickup openpilot therefore saw lanes 2.2 m wide instead of 3.5 m, and the speed estimate was 1.5 times too low:
"60 km/h" were 80-90. The GPS route distance corrects that, but only with a destination set and after 25-110 s, and the speed scale
of the car before (SpeedScaleCalibrator) refuses a step that big.

Lanes are about equally wide everywhere, so the width gives the height within seconds: 288 recorded drives of the small car
(true scale 0.80): 0.67-0.95, 90 % of them within 0.72-0.86; 12 drives of the pickup (true 1.32): 1.00-1.43. Three of those twelve
were found this way: a loaded save had brought the pickup back and nobody noticed.

Some lanes really are narrow (or the car rides on a line): the width alone called the small car another vehicle in 4 of 276 drives. So
the body in the picture has to be another one too: 0.174-0.21 of the picture wide for the small car, 0.154-0.172 for the pickup.

The scale is the same number as the speed scale: true speed / speed in the 3.1 m geometry = true camera height / 3.1 m."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import numpy as np

# scale x lane width (mean of the widths 10 m and 30 m ahead) with the virtual camera at 1.5 m in the 3.1 m geometry.
# Small car: 0.80 x 3.49 m (median of 275 drives)
WIDTH_K = 2.79


@dataclass
class CameraHeightConfig:
    """Notices from the lane width that this vehicle's chase camera is higher or lower than the last one's."""

    enabled: bool = True
    min_prob: float = 0.6  # both lines of our lane at least this sure
    max_yaw: float = 0.05  # rad/s: straight road only
    min_v: float = 5.0  # m/s
    first_n: int = 60  # sure pictures (20 a second) before a vehicle never measured gets its first scale
    check_n: int = 160  # sure pictures before the scale of the last drive is doubted
    change: float = 1.27  # width and stored scale disagree by more than this factor -> another vehicle
    # the same, upwards, when the car's body in the picture is another one, too. Not downwards: really wide lanes are common (9 of 276
    # drives of the small car would have become an even lower one)
    change_body: float = 1.12
    # After a change the width is measured again in the corrected picture: with a camera far too high the model sees the lanes less narrow
    # than they are (pickup: 1.17-1.23, the second time 1.24-1.31, true 1.32)
    again_n: int = 100  # sure pictures for that
    again_wait_s: float = 3.0  # until the model has forgotten the old view
    again_tol: float = 0.06  # closer than this: finished
    again_max: int = 3
    same_body: float = 0.065  # own-car box (share of the picture width) within this of the last one's: the same car, whatever the lanes say
    scale_range: tuple[float, float] = (0.55, 1.8)  # outside: the two lines are not one lane


# a scale this close to the profile's own: the pictures stay as they are (all tuning was done with them)
SAME_GEOMETRY = 0.12


def geometry(scale: float, ref: float) -> float:
    """How much higher and farther back this vehicle's chase camera is than the one the profile's numbers belong to."""
    k = scale / ref
    return 1.0 if 1.0 / (1.0 + SAME_GEOMETRY) <= k <= 1.0 + SAME_GEOMETRY else k


class CameraHeight:
    """see() once per model picture → the scale to go on with when this is another vehicle (then up to again_max better values);
    otherwise None. width: always as if the virtual camera were still at 1.5 m in the 3.1 m geometry."""

    def __init__(self, scale: float | None, cfg: CameraHeightConfig | None = None, body: float | None = None) -> None:
        self.cfg = cfg or CameraHeightConfig()
        self.body = body  # width of our own car in the picture when the scale was stored; None = not known
        self.body_now: float | None = None  # the same, measured now (the YOLO thread sets it)
        self.reset(scale)

    def reset(self, scale: float | None) -> None:
        """scale: the one in use for this vehicle; None = never measured. Also when the player gets into a car again."""
        self.scale = scale
        self.widths: deque[float] = deque(maxlen=self.cfg.check_n)
        self.done = False
        self.again = 0  # changes made in this vehicle
        self.not_before = -1e9
        self.by_width: float | None = None  # what the width says so far (log)

    def see(self, now: float, width: float, prob: float, v: float, yaw: float) -> float | None:
        c = self.cfg
        if not c.enabled or self.done or now < self.not_before or prob < c.min_prob or abs(yaw) > c.max_yaw or v < c.min_v or width <= 0.0:
            return None
        self.widths.append(width)
        if len(self.widths) < (c.again_n if self.again else c.first_n if self.scale is None else c.check_n):
            return None
        s = WIDTH_K / float(np.median(self.widths))
        self.by_width = s
        if not c.scale_range[0] <= s <= c.scale_range[1]:
            self.widths.clear()
            return None
        lower = higher = c.change
        if self.again:
            lower = higher = 1.0 + c.again_tol
        elif self.scale is not None and self.body is not None:
            if self.body_now is None:
                return None  # the widths go on sliding until the car is measured
            if abs(self.body_now / self.body - 1.0) < c.same_body:
                self.done = True
                return None
            higher = c.change_body
        if self.again > c.again_max or (self.scale is not None and 1.0 / lower <= s / self.scale <= higher):
            self.done = True
            return None
        self.scale = s
        self.again += 1
        self.not_before = now + c.again_wait_s
        self.widths.clear()
        return s
