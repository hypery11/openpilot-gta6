"""遊戲車輛的「搖桿 → 曲率」增益模型 G(v)。

預設值以 GTA V（RAGE）社群重寫的轉向邏輯為代理：
  wheel = u · f(v) · 40°，f(v) = 1（v < 3 m/s）否則 min(1, 0.15 + 0.9^(v − 7.2))
  κ ≈ tan(wheel) / L，L = 2.7 m
G(v) 定義為小訊號斜率 dκ/du（u = 1 為搖桿推到底），單位 1/m。
GTA6 解鎖後要用 tools/sysid.py 實測並覆寫成查表。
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
    """GTA V 代理模型的速度遞減係數。"""
    if v < 3.0:
        return 1.0
    return min(1.0, 0.15 + 0.9 ** (v - 7.2))


def proxy_gain(v: float) -> float:
    """代理模型的 G(v)（1/m per unit stick）。"""
    return STEER_LOCK_RAD * gta_speed_factor(v) / WHEELBASE_M


@dataclass
class GainTable:
    """G(v) 查表（線性內插，兩端外插為常數）。"""

    v: list[float] = field(default_factory=lambda: [0.0, 3.0, 5.0, 7.5, 10.0, 15.0, 20.0, 25.0, 30.0, 40.0])
    g: list[float] = field(default_factory=list)

    def __post_init__(self) -> None:
        if not self.g:
            self.g = [proxy_gain(x) for x in self.v]
        if len(self.v) != len(self.g) or len(self.v) < 2:
            raise ValueError("GainTable 的 v 與 g 長度必須相同且至少 2 點")

    def __call__(self, v: float) -> float:
        return float(np.interp(abs(v), self.v, self.g))

    @classmethod
    def load(cls, path: str | Path) -> "GainTable":
        d = json.loads(Path(path).read_text())
        return cls(v=list(d["v"]), g=list(d["g"]))

    def save(self, path: str | Path, meta: dict | None = None) -> None:
        Path(path).write_text(json.dumps({"v": self.v, "g": self.g, "meta": meta or {}}, indent=2))
