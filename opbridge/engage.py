#!/usr/bin/env python3
"""「接合開關」：像量產車往下撥兩下排檔桿開啟駕駛輔助。實體手把（接在 Mac 上的 DualSense）：

  Create 鍵按兩下（0.6 s 內）  → 開啟自動駕駛（openpilot 接手，含 AEB、導航轉彎、卡住脫困）
  再按兩下                      → 關閉
  開著時踩煞車、打方向、按其他鍵（超過 0.25 s）→ 立刻關閉，交還給駕駛（量產車也是：踩煞車或扭方向盤就解除）
  只踩油門 → 不關閉：rpbridge 把油門疊加在自動駕駛上（加速，方向盤仍由 openpilot 控制；openpilot 也是這樣）。
  遙測沒有 TEL_GAS_OVERRIDE（舊版 bridge、--no-merge-gas）時踩油門 = 整個交還，所以照舊關閉

Create 鍵在 rpbridge 被攔截（--intercept-buttons，預設 0x2000）：不會傳給 PS5，所以按兩下對遊戲沒有任何影響。
手把狀態來自 rpbridge 的遙測（human = 實體手把原始狀態，仲裁前）。
"""

from __future__ import annotations

from dataclasses import dataclass

from opgta6 import protocol as P

BUTTONS = {"create": P.BTN_SHARE, "down": P.BTN_DPAD_DOWN, "touchpad": P.BTN_TOUCHPAD, "l3": P.BTN_L3}


@dataclass
class EngageConfig:
    arm_button: int = P.BTN_SHARE
    double_s: float = 0.6  # 兩下之間最多隔多久
    override_s: float = 0.25  # 駕駛輸入（搖桿、扳機、其他按鍵）持續這麼久 → 關閉


class EngageSwitch:
    def __init__(self, cfg: EngageConfig | None = None) -> None:
        self.cfg = cfg or EngageConfig()
        self.armed = False
        self.last_event = ""
        self._prev = False
        self._t_press: float | None = None
        self._ov_since: float | None = None

    def update(self, now: float, human: P.Pad | None, gas_merged: bool = False) -> str | None:
        """一筆實體手把狀態 → "engage" / "disengage" / None（沒變化）。沒有手把資料 → 不變。
        gas_merged：bridge 正把這個油門疊加在自動駕駛上（遙測 TEL_GAS_OVERRIDE）→ 油門不算接管。"""
        if human is None:
            return None
        c = self.cfg
        ev = None
        pressed = bool(human.buttons & c.arm_button)
        if pressed and not self._prev:  # 按下的瞬間
            if self._t_press is not None and now - self._t_press <= c.double_s:
                self.armed = not self.armed
                ev = "engage" if self.armed else "disengage"
                self.last_event = "double-press: " + ("engaged" if self.armed else "disengaged")
                self._t_press = None
            else:
                self._t_press = now
        self._prev = pressed
        if self.armed and ev is None:
            other = P.Pad(human.buttons & ~c.arm_button, human.lx, human.ly, human.rx, human.ry, human.l2,
                          0 if gas_merged else human.r2)
            if other.human_active():
                if self._ov_since is None:
                    self._ov_since = now
                elif now - self._ov_since >= c.override_s:
                    self.armed = False
                    ev = "disengage"
                    what = "brake" if human.l2 > P.OVERRIDE_TRIGGER else "steering" if abs(human.lx) > P.OVERRIDE_STICK_X \
                        else "throttle" if human.r2 > P.OVERRIDE_TRIGGER else "controller input"
                    self.last_event = f"driver override ({what}): disengaged"
            else:
                self._ov_since = None
        else:
            self._ov_since = None
        return ev
