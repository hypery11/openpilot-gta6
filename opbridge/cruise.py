"""openpilot 的定速設定：模擬 Honda 的巡航按鈕。"""

from __future__ import annotations

from opendbc.car.honda.values import CruiseButtons


class CruiseSetter:
    """用 RES/ACCEL、DECEL/SET 短按把 openpilot 的巡航速度調到目標（公制：每按 1 km/h）。"""

    HOLD_TICKS = 8  # 80 ms 按住、80 ms 放開（< 長按 0.5 s）

    def __init__(self, target_kph: float | None) -> None:
        self.target = target_kph
        self.phase = 0

    def button(self, active: bool, v_cruise_kph: float) -> int:
        if self.target is None or not active or v_cruise_kph <= 0 or v_cruise_kph > 250:
            self.phase = 0
            return 0
        diff = self.target - v_cruise_kph
        if self.phase == 0 and abs(diff) < 0.5:
            return 0
        self.phase = (self.phase + 1) % (2 * self.HOLD_TICKS)
        if self.phase < self.HOLD_TICKS:
            return CruiseButtons.RES_ACCEL if diff > 0 else CruiseButtons.DECEL_SET
        return 0

