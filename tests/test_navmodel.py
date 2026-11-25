"""opbridge/navmodel.py：GPS 指示 → N16 導航模型的 `navigation` 輸入，以及和 openpilot 補丁 0006 的一致性。"""

import math
import types
from pathlib import Path

import numpy as np
import pytest

from opbridge.navinstr import TurnInstr
from opbridge.navmodel import NAV_LEN, maneuver, nav_instruction, navigation_vector, valhalla_code

PATCH = Path(__file__).resolve().parents[1] / "opbridge/patches/0006-openpilot-nav-model.patch"

CASES = [
    (TurnInstr("left", 87.0, "turn"), 15),
    (TurnInstr("right", 20.0, "turn"), 10),
    (TurnInstr("left", 300.0, "keep"), 24),
    (TurnInstr("right", 1200.0, "keep"), 23),
    (TurnInstr("left", 40.0, "other"), 13),  # 左迴轉（3 個字）
    (TurnInstr("other", 40.0, "turn"), 13),  # 箭頭方向不明（直行、迴轉…）
    (TurnInstr("other", 40.0, "keep"), 13),
]


@pytest.mark.parametrize("instr,code", CASES)
def test_valhalla_codes(instr, code):
    assert valhalla_code(instr) == code
    v = navigation_vector(instr)
    assert v.shape == (NAV_LEN,) == (47,) and v.dtype == np.float32
    assert v[:46].sum() == 1.0 and v[code] == 1.0
    assert v[46] == pytest.approx(instr.dist_m / 100.0)


def test_right_in_20_m():
    v = navigation_vector(TurnInstr("right", 20.0))
    assert np.flatnonzero(v).tolist() == [10, 46]
    assert v[46] == pytest.approx(0.2)


@pytest.mark.parametrize("instr", [None, TurnInstr("left", None), TurnInstr("right", math.nan)])
def test_no_instruction_or_unread_distance_is_all_zeros(instr):
    # 距離 0 的動作 = 「現在就轉」：讀不到距離時寧可不給
    assert valhalla_code(instr) is None
    assert maneuver(instr) is None
    assert not navigation_vector(instr).any()


def test_traveled_distance_brings_the_maneuver_closer_then_drops_it():
    instr = TurnInstr("left", 50.0)
    assert maneuver(instr, traveled_m=12.0) == (38.0, "turn", "left")
    assert navigation_vector(instr, traveled_m=12.0)[46] == pytest.approx(0.38)
    assert maneuver(instr, traveled_m=50.0) == (0.0, "turn", "left")
    assert maneuver(instr, traveled_m=50.5) is None  # 開過頭：和 openpilot 一樣丟掉（distance < 0）
    assert not navigation_vector(instr, traveled_m=50.5).any()


def _patched_openpilot_helpers() -> dict:
    """補丁 0006 加進 openpilot/selfdrive/navigation/helpers.py 的程式（valhalla_type、navigation_input）。"""
    added, in_file = [], False
    for line in PATCH.read_text().splitlines():
        if line.startswith("diff --git"):
            in_file = line.endswith("b/openpilot/selfdrive/navigation/helpers.py")
        elif in_file and line.startswith("+") and not line.startswith("+++"):
            added.append(line[1:])
    ns: dict = {}
    exec(compile("\n".join(added), str(PATCH), "exec"), ns)  # noqa: S102  自己的補丁檔
    return ns


def test_same_vector_as_modeld_with_the_patch():
    # run.py 送出的 (distance, type, modifier) 經 modeld 的 navigation_input() → 要等於 navigation_vector()
    op = _patched_openpilot_helpers()
    for instr, _ in CASES + [(TurnInstr("left", 0.0), 15)]:
        for traveled in (0.0, 5.0):
            dist, typ, mod = maneuver(instr)
            got = op["navigation_input"]([types.SimpleNamespace(distance=dist, type=typ, modifier=mod)], traveled)
            np.testing.assert_array_equal(got, navigation_vector(instr, traveled_m=traveled))
    assert op["navigation_input"]([], 0.0).shape == (47,)


def test_nav_instruction_message():
    pytest.importorskip("openpilot.cereal.messaging")
    msg = nav_instruction(TurnInstr("right", 20.0), traveled_m=2.0)
    assert msg.valid and msg.which() == "navInstruction"
    ni = msg.navInstruction
    assert [(m.distance, m.type, m.modifier) for m in ni.allManeuvers] == [(18.0, "turn", "right")]
    assert ni.maneuverDistance == pytest.approx(18.0) and ni.maneuverPrimaryText == "Turn right"
    empty = nav_instruction(None)
    assert empty.valid and len(empty.navInstruction.allManeuvers) == 0
