"""Control values -> pad packet. The autopilot only moves left stick X, R2 and L2 (the latency test may also use the right stick)."""

from __future__ import annotations

from ..protocol import CMD_AUTOPILOT, CMD_ESTOP, Pad, stick_from_float, trigger_from_float


def make_pad(steer: float, throttle: float, brake: float, rx: float = 0.0, ry: float = 0.0) -> Pad:
    """steer: + = right; throttle/brake: 0..1. Never produces any buttons."""
    if throttle > 0.0 and brake > 0.0:
        throttle = 0.0  # mutual-exclusion safeguard: brake wins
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
