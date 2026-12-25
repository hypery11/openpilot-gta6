"""Position of the GPS line kept for route following (opbridge/turnassist.py: kept_offset), "keep left" with the line on the right
(opbridge/supervisor.py: keep_explains), and the waiting time before a stuck car reverses (configs/default.toml)."""
import dataclasses
import math
import tomllib
from pathlib import Path

import pytest

from opbridge.navinstr import TurnInstr
from opbridge.supervisor import keep_explains
from opbridge.turnassist import TurnAssist, kept_offset
from opgta6.control.recovery import RecoveryConfig

K = 2.75  # real metres per map metre


def _samples(*parts, rate=4.0, now=100.0):
    """parts: (seconds, line position in real metres), oldest first -> [(time, map metres)]"""
    out, t = [], now - sum(s for s, _ in parts)
    for s, y in parts:
        out += [(t + i / rate, y / K) for i in range(int(s * rate))]
        t += s
    return out


def test_lane_change_just_before_the_turn():
    # D69: 5 s in the lane beside the turn lane (line 2.9 m to the right), then 3 s in the turn lane (1.0 m)
    assert kept_offset(_samples((5.0, -2.9), (3.0, -1.0)), 100.0, K, turning=True) == pytest.approx(-1.0, abs=0.05)


def test_steady_position_is_kept():
    assert kept_offset(_samples((8.0, -0.7)), 100.0, K, turning=True) == pytest.approx(-0.7, abs=0.05)


def test_limited_in_a_turn():
    assert kept_offset(_samples((8.0, -2.6)), 100.0, K, turning=True) == pytest.approx(-1.2)
    assert kept_offset(_samples((8.0, 2.6)), 100.0, K, turning=True) == pytest.approx(1.2)
    assert kept_offset(_samples((8.0, -2.6)), 100.0, K, turning=False) == pytest.approx(-2.6, abs=0.05)
    assert kept_offset(_samples((8.0, -9.0)), 100.0, K, turning=False) == pytest.approx(-3.0)


@pytest.mark.parametrize("samples", [
    [],
    _samples((1.0, -1.0)),  # too few
    _samples((6.0, -1.0), (3.0, 0.0))[:24],  # the last reading is 3 s old
    [(t, y + (1.5 if i % 2 else -1.5)) for i, (t, y) in enumerate(_samples((8.0, 0.0)))],  # scattered
])
def test_nothing_usable_means_along_the_line(samples):
    assert kept_offset(samples, 100.0, K, turning=True) == 0.0


def test_keep_instruction_explains_only_its_own_side():
    assert keep_explains("left", 5.0) and keep_explains("right", -5.0)
    assert not keep_explains("left", -5.0) and not keep_explains("right", 5.0)  # D69: keep left, the line 5-9 m to the right
    assert keep_explains("left", -0.5) and keep_explains("right", 0.5)  # still on the line
    assert keep_explains("left", None) and keep_explains("right", None)  # line not read: as before
    assert not keep_explains(None, 5.0)


def test_looking_back_while_reversing_does_not_finish_the_turn():
    """D69: the car stood in front of the corner, R3 turned the camera round, "driver turn done (yaw 180 deg)"."""
    ta, t = TurnAssist(), 0.0

    def step(deg_right, v, secs, **kw):
        nonlocal t
        for _ in range(int(secs / 0.05)):
            t += 0.05
            ta.update(t, TurnInstr("right", 10.0), -math.radians(deg_right), v, True, corner_m=3.0, **kw)

    step(0, 3.0, 3.0)
    assert ta.phase == "manual"
    step(179.5, 1.5, 4.0, looking_back=True)
    assert ta.phase == "manual" and abs(ta.turned_deg) < 1.0
    step(20, 3.0, 1.0)
    assert ta.phase == "manual" and ta.turned_deg == pytest.approx(20.0)
    step(112, 3.0, 0.5)
    assert ta.phase == "exit"


def test_the_file_does_not_undo_recovery_defaults():
    """D30's fix (wait 3 s) sat in the code while the file still said 1.5 s: 19 of 36 stuck cars reversed too early."""
    on_purpose = {"reverse_s", "reverse_l2", "reverse_blocked_s"}
    with (Path(__file__).parents[1] / "configs/default.toml").open("rb") as f:
        file = tomllib.load(f)["recovery"]
    code = {f.name: f.default for f in dataclasses.fields(RecoveryConfig)}
    assert {k for k, v in file.items() if code[k] != v} <= on_purpose
