#!/usr/bin/env python3
"""Phantom lead filter: confirm openpilot's vision lead with YOLO (on a real car openpilot confirms it with radar).

The virtual windshield camera (opbridge/frames.VirtualCamera) fills in the road hidden by our own car in the chase camera
(out to about 11 m ahead) with earlier frames. The model often takes the far seam of the filled area for a car "at our
speed, 8–15 m ahead": in the 2026-11-20 logs such a lead was present 0–19% of the time while driving, median distance
11.5 m, and YOLO saw nothing. openpilot slows down for it (MPC following,
and e2e longitudinal brakes too), so the car crawls stop-and-go.

Rule: we are moving, the model lead (modelV2.leadsV3[0]) is in the seam zone, moving at about our speed, and YOLO detects nothing on the
path that close; after 0.4 s it is judged a phantom. We then write the veto file (opbridge/patches/0007): radard drops
vision leads closer than max_x, and the longitudinal planner skips e2e longitudinal meanwhile. As soon as YOLO sees
something, or the lead leaves the seam zone, the veto is lifted.

Off by default since 2026-12-20 (--lead-veto on brings it back). Pictures of every lead it would hide while openpilot drives, 11.9 h:
in the low car 10 of 10 were real (moped, bus, van, tanker, crash barrels), one of them seen by YOLO too, but 9 m farther away than
by openpilot. Real seams showed up with tall vehicles at 4-6 km/h and were hidden for less than a second, which changes nothing.
"""

from __future__ import annotations

import os
import time
from dataclasses import dataclass

VETO_FILE = os.getenv("OPGTA6_LEAD_VETO_FILE", "/tmp/opgta6_lead_veto")  # launch_op.sh gives openpilot the same path


@dataclass
class LeadVetoConfig:
    x_min: float = 6.0  # model lead x (m, virtual camera frame): seam zone
    x_max: float = 18.0
    max_dv: float = 1.2  # |lead speed − ego speed| (m/s): it moves with us
    max_y: float = 1.5
    min_prob: float = 0.4
    # Below this speed of ours nothing is hidden: the seam is known by moving with us, at a standstill every waiting car does.
    # 2026-12-20 (D72): moped 9.6 m ahead at a red light, openpilot 0.99 sure, unknown to YOLO in the dark -> hidden -> drove
    # off into it. Seen in pictures, 41 hidden leads in 3.2 h: 36 at a standstill; in the small car something stood there 9 of 9
    # times. A real seam is hidden again as soon as the car creeps
    min_v_ego: float = 1.0
    confirm_margin_m: float = 6.0  # YOLO sees something on the path within x + this → the lead is real
    on_s: float = 0.4
    yolo_max_age_s: float = 0.5  # YOLO result too old (thread stalled) → no veto
    margin_x: float = 3.0  # veto range = lead x + this (real leads farther away are kept)


class LeadVeto:
    def __init__(self, cfg: LeadVetoConfig | None = None) -> None:
        self.cfg = cfg or LeadVetoConfig()
        self.since: float | None = None
        self.max_x = 0.0
        self.count = 0  # number of vetoes (for logging)

    def update(self, now: float, lead: tuple[float, float, float, float] | None, v_ego: float,
               yolo_t: float, yolo_gap: float | None) -> float:
        """lead: model lead (x, y, v, prob) or None; yolo_t: time of the latest YOLO result (Aeb.obs_t);
        yolo_gap: gap to the nearest obstacle on the path in that result (m, from our front bumper), or None.
        Returns max_x (> 0 = vetoing)."""
        c = self.cfg
        cand = False
        if lead is not None and now - yolo_t <= c.yolo_max_age_s and v_ego >= c.min_v_ego:
            x, y, v, p = lead
            cand = (p >= c.min_prob and c.x_min <= x <= c.x_max and abs(y) <= c.max_y and abs(v - v_ego) <= c.max_dv
                    and (yolo_gap is None or yolo_gap > x + c.confirm_margin_m))
        if not cand:
            self.since, self.max_x = None, 0.0
            return 0.0
        if self.since is None:
            self.since = now
        if now - self.since >= c.on_s:
            if self.max_x == 0.0:
                self.count += 1
            self.max_x = lead[0] + c.margin_x
        return self.max_x


def write_veto(max_x: float, path: str = VETO_FILE) -> None:
    """openpilot (opgta6_veto.py) reads "<time.monotonic()> <max_x>",
    valid for 0.3 s. Written atomically (temp file, then rename)."""
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        f.write(f"{time.monotonic():.3f} {max_x:.2f}\n")
    os.replace(tmp, path)
