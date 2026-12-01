"""Human controller input: no controller, scripted for tests, preview-window keyboard (W/S throttle/brake, A/D steering, smooth ramps to mimic an analog stick).

To the bridge the keyboard is a physical controller (telemetry TEL_GAMEPAD, human field); above the thresholds it takes over per the arbitration rules.

OpenCV's waitKey reports only "press / auto-repeat" events, never release, and with two keys held macOS repeats only
the last one. So prefer reading the real key state with Quartz CGEventSourceKeyState (trusted only after it has verified itself
against waitKey events); when unavailable, fall back to a time-window estimate where "a recent event means held".
"""

from __future__ import annotations

import ctypes
import math
import subprocess
import threading
import time

from ..protocol import STICK_MAX, Pad


class NoHuman:
    """No controller connected."""

    present = False

    def pad(self) -> Pad:
        return Pad()


class ScriptedHuman:
    """For tests: controller state set directly by code (thread-safe)."""

    present = True

    def __init__(self) -> None:
        self._pad = Pad()
        self._lock = threading.Lock()

    def set(self, pad: Pad) -> None:
        with self._lock:
            self._pad = Pad(pad.buttons, pad.lx, pad.ly, pad.rx, pad.ry, pad.l2, pad.r2)

    def pad(self) -> Pad:
        with self._lock:
            p = self._pad
            return Pad(p.buttons, p.lx, p.ly, p.rx, p.ry, p.l2, p.r2)


# macOS virtual key codes (kVK_*)
_VK = {"w": 13, "a": 0, "s": 1, "d": 2, "up": 126, "down": 125, "left": 123, "right": 124}
# Arrow key codes from cv2.waitKeyEx on the Cocoa backend (NSUpArrowFunctionKey, etc.)
_CV_ARROWS = {63232: "up", 63233: "down", 63234: "left", 63235: "right"}
_ACTIONS = {"w": "throttle", "up": "throttle", "s": "brake", "down": "brake", "a": "left", "left": "left", "d": "right", "right": "right"}


def _key_repeat_settings() -> tuple[float, float]:
    """macOS "delay until repeat" and "key repeat interval" (seconds); defaults if they can't be read."""
    out = []
    for name, default in (("InitialKeyRepeat", 25), ("KeyRepeat", 6)):
        try:
            r = subprocess.run(["defaults", "read", "-g", name], capture_output=True, text=True, timeout=1.0)
            out.append(float(r.stdout.strip()) * 0.015 if r.returncode == 0 else default * 0.015)
        except (OSError, ValueError, subprocess.SubprocessError):
            out.append(default * 0.015)
    return out[0], out[1]


class _QuartzKeys:
    def __init__(self) -> None:
        self.fn = None
        try:
            cg = ctypes.cdll.LoadLibrary("/System/Library/Frameworks/CoreGraphics.framework/CoreGraphics")
            fn = cg.CGEventSourceKeyState
            fn.restype = ctypes.c_bool
            fn.argtypes = [ctypes.c_int32, ctypes.c_uint16]
            self.fn = fn
        except (OSError, AttributeError):
            pass

    def down(self, name: str) -> bool:
        if self.fn is None:
            return False
        return bool(self.fn(0, _VK[name]))  # kCGEventSourceStateCombinedSessionState


class KeyboardHuman:
    """Preview-window keyboard -> analog controller. feed_key() / update() are called from the main thread (cv2 window); pad() can be read from any thread."""

    present = True

    def __init__(
        self,
        steer_rate: float = 2.5,  # stick travel speed (full scale per second)
        steer_return: float = 4.0,
        throttle_rate: float = 2.0,
        throttle_release: float = 4.0,
        brake_rate: float = 3.0,
        brake_release: float = 5.0,
        use_quartz: bool = True,
    ) -> None:
        self.rates = (steer_rate, steer_return, throttle_rate, throttle_release, brake_rate, brake_release)
        self.steer = self.throttle = self.brake = 0.0
        self._pad = Pad()
        self._lock = threading.Lock()
        self._last_evt: dict[str, float] = {}
        self._first_evt: dict[str, float] = {}
        self._last_any = -1e9
        self.initial_delay, self.repeat = _key_repeat_settings()
        self.quartz = _QuartzKeys() if use_quartz else None
        self.quartz_ok: bool | None = None  # None = not verified yet
        self._q_hits = 0
        self._q_miss = 0
        self._t_prev = time.monotonic()
        self.quit = False
        self.reset_request = False

    def feed_key(self, key: int, now: float | None = None) -> None:
        """Handle one cv2.waitKeyEx return value (-1 = no key). now is only given in tests."""
        if key is None or key < 0:
            return
        now = time.monotonic() if now is None else now
        name = _CV_ARROWS.get(key)
        if name is None:
            ch = chr(key & 0xFFFF).lower()
            if ch in ("w", "a", "s", "d"):
                name = ch
            elif ch == "r":
                self.reset_request = True
            elif ch == "q" or key == 27:
                self.quit = True
        if name is None:
            return
        if now - self._last_evt.get(name, -1e9) > self.initial_delay + 0.25:
            self._first_evt[name] = now  # a new press
        self._last_evt[name] = now
        self._last_any = now
        if self.quartz is not None and self.quartz.fn is not None and self.quartz_ok is None:
            if self.quartz.down(name):
                self._q_hits += 1
                if self._q_hits >= 1:
                    self.quartz_ok = True
            else:
                self._q_miss += 1
                if self._q_miss >= 4 and self._q_hits == 0:
                    self.quartz_ok = False

    def _held(self, name: str, now: float) -> bool:
        if self.quartz_ok and now - self._last_any < 3.0:
            return self.quartz.down(name)
        last = self._last_evt.get(name)
        if last is None:
            return False
        first = self._first_evt.get(name, last)
        window = self.initial_delay + 0.12 if last == first else self.repeat + 0.12
        return now - last < window

    def update(self, now: float | None = None) -> Pad:
        """Ramp up / down by key state and update the controller values. now is only given in tests."""
        now = time.monotonic() if now is None else now
        dt = min(0.1, max(0.0, now - self._t_prev))
        self._t_prev = now
        held = {a: False for a in ("throttle", "brake", "left", "right")}
        for name, action in _ACTIONS.items():
            if self._held(name, now):
                held[action] = True
        sr, sret, tr, trel, br, brel = self.rates
        target = (1.0 if held["right"] else 0.0) - (1.0 if held["left"] else 0.0)
        rate = sr if target != 0.0 and (target * self.steer >= 0.0) else sret
        self.steer = _approach(self.steer, target, rate * dt)
        self.throttle = _approach(self.throttle, 1.0 if held["throttle"] else 0.0, (tr if held["throttle"] else trel) * dt)
        self.brake = _approach(self.brake, 1.0 if held["brake"] else 0.0, (br if held["brake"] else brel) * dt)
        pad = Pad(lx=int(round(self.steer * STICK_MAX)), r2=int(round(self.throttle * 255)), l2=int(round(self.brake * 255)))
        with self._lock:
            self._pad = pad
        return pad

    def pad(self) -> Pad:
        with self._lock:
            p = self._pad
            return Pad(p.buttons, p.lx, p.ly, p.rx, p.ry, p.l2, p.r2)


def _approach(x: float, target: float, step: float) -> float:
    if abs(target - x) <= step:
        return target
    return x + math.copysign(step, target - x)
