"""Stick -> curvature gain model G(v) for the game car.

Defaults use the community rewrite of GTA V (RAGE) steering logic as a proxy:
  wheel = u · f(v) · 40°, f(v) = 1 (v < 3 m/s), otherwise min(1, 0.15 + 0.9^(v − 7.2))
  κ ≈ tan(wheel) / L，L = 2.7 m
G(v) is defined as the small-signal slope dκ/du (u = 1 is the stick pushed fully), in 1/m.
Once GTA6 is unlocked, measure it with tools/sysid.py and override it with a lookup table.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

STEER_LOCK_RAD = math.radians(40.0)
WHEELBASE_M = 2.7


def gta_speed_factor(v: float) -> float:
    """Speed falloff factor of the GTA V proxy model."""
    if v < 3.0:
        return 1.0
    return min(1.0, 0.15 + 0.9 ** (v - 7.2))


def proxy_gain(v: float) -> float:
    """G(v) of the proxy model (1/m per unit stick)."""
    return STEER_LOCK_RAD * gta_speed_factor(v) / WHEELBASE_M


@dataclass
class GainTable:
    """G(v) lookup table (linear interpolation, constant extrapolation at both ends)."""

    v: list[float] = field(default_factory=lambda: [0.0, 3.0, 5.0, 7.5, 10.0, 15.0, 20.0, 25.0, 30.0, 40.0])
    g: list[float] = field(default_factory=list)

    def __post_init__(self) -> None:
        if not self.g:
            self.g = [proxy_gain(x) for x in self.v]
        if len(self.v) != len(self.g) or len(self.v) < 2:
            raise ValueError("GainTable v and g must have the same length and at least 2 points")

    def __call__(self, v: float) -> float:
        return float(np.interp(abs(v), self.v, self.g))

    @classmethod
    def load(cls, path: str | Path) -> "GainTable":
        d = json.loads(Path(path).read_text())
        return cls(v=list(d["v"]), g=list(d["g"]))

    def save(self, path: str | Path, meta: dict | None = None) -> None:
        Path(path).write_text(json.dumps({"v": self.v, "g": self.g, "meta": meta or {}}, indent=2))
