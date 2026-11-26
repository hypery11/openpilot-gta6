"""The driving plan the perception layer produces for each frame."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np


@dataclass
class Plan:
    """Driving plan for one frame. Ego frame: x forward, y left (meters); curvature is positive to the left."""

    t_capture_ns: int
    valid: bool = False
    # lateral
    curvature: float | None = None  # desired curvature 1/m (left positive)
    path_xy: np.ndarray | None = None  # (N, 2) desired path
    lateral_offset_m: float | None = None  # lane center lateral position relative to ego (left positive)
    heading_err_rad: float | None = None  # route heading relative to the car heading (left positive)
    # longitudinal
    v_est: float | None = None  # estimated speed m/s
    target_speed: float | None = None  # speed limit suggested by perception m/s
    lead_dist_m: float | None = None
    lead_ttc_s: float | None = None
    emergency_brake: bool = False
    stop_request: bool = False
    confidence: float = 0.0
    sources: list[str] = field(default_factory=list)
    debug: dict[str, Any] = field(default_factory=dict)
