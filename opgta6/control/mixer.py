"""控制量 → 手把封包。自動駕駛只動左搖桿 X、R2、L2（延遲測試另外允許右搖桿）。"""

from __future__ import annotations

from ..protocol import CMD_AUTOPILOT, CMD_ESTOP, Pad, stick_from_float, trigger_from_float


def make_pad(steer: float, throttle: float, brake: float, rx: float = 0.0, ry: float = 0.0) -> Pad:
    """steer：+ = 右；throttle/brake：0..1。不會產生任何按鈕。"""
    if throttle > 0.0 and brake > 0.0:
        throttle = 0.0  # 互斥保險：煞車優先
    return Pad(
        buttons=0,
        lx=stick_from_float(steer),
        ly=0,
        rx=stick_from_float(rx),
        ry=stick_from_float(ry),
        l2=trigger_from_float(brake),
        r2=trigger_from_float(throttle),
    )


def command_flags(active: bool, estop: bool = False) -> int:
    flags = CMD_AUTOPILOT if active else 0
    if estop:
        flags |= CMD_ESTOP
    return flags
