#!/usr/bin/env python3
"""遊戲 GPS 指示（opbridge/navinstr.py 的 TurnInstr）→ comma N16 導航駕駛模型的 `navigation` 輸入。

N16 nav model（openpilot `nav-model-integration` 分支，HF `96244b1f…/12800`）比 big model 多兩個輸入：
- `navigation`：47 維 = 下一個 Valhalla 動作的 one-hot（46 類）＋ 到該動作的距離／100（公尺）；
- `nav_map`：256×256 路線地圖（目前填 0）。

通道：run.py 用 cereal `navInstruction` 發布（`allManeuvers` 只放這一個動作）；openpilot 補丁 0006 讓 modeld
在載入的模型有導航輸入時訂閱它，用分支原本的 `navigation_input()` 轉成 47 維，訊息超過 OPGTA6_NAV_TIMEOUT（1 s）
就當沒有指示（全 0）。沒有導航輸入的模型（small、big）完全不受影響。

  TurnInstr(side, dist_m, kind)      allManeuvers（type, modifier）   Valhalla 代號
  turn  left                          turn / left                      15（left）
  turn  right                         turn / right                     10（right）
  keep  left                          fork / left                      24（stay left）
  keep  right                         fork / right                     23（stay right）
  其他（迴轉、直行、方向不明…）       turn / uturn                     13（U-turn）
  沒有指示框、或讀不到距離             （不放動作）                     全 0

讀不到距離時不送：距離 0 的動作等於「現在就轉」，正是打方向燈給轉彎意圖時「一拿到就轉、開上人行道」的情況。

run.py 的用法（10 Hz 發布最新的指示；traveled_m = OCR 之後開了多遠，modeld 只會再補上訊息本身的延遲）：

  pm = messaging.PubMaster(["navInstruction"])
  pm.send("navInstruction", nav_instruction(instr, traveled_m=v * (now - t_ocr)))
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from opbridge.navinstr import TurnInstr

VALHALLA_COMMAND_COUNT = 46  # one-hot 長度；第 47 維是距離／100
NAV_LEN = VALHALLA_COMMAND_COUNT + 1
LEFT, RIGHT, KEEP_LEFT, KEEP_RIGHT, UTURN = 15, 10, 24, 23, 13

# 動作 → navInstruction.allManeuvers 的 (type, modifier)：openpilot 的 valhalla_type() 把它們換回上面的代號
_MANEUVER = {LEFT: ("turn", "left"), RIGHT: ("turn", "right"), KEEP_LEFT: ("fork", "left"),
             KEEP_RIGHT: ("fork", "right"), UTURN: ("turn", "uturn")}
_TEXT = {LEFT: "Turn left", RIGHT: "Turn right", KEEP_LEFT: "Keep left", KEEP_RIGHT: "Keep right", UTURN: "Make a U-turn"}


def valhalla_code(instr: TurnInstr | None) -> int | None:
    """指示 → Valhalla 動作代號；沒有指示或讀不到距離 → None。"""
    if instr is None or instr.dist_m is None or not math.isfinite(instr.dist_m):
        return None
    if instr.kind == "turn" and instr.side in ("left", "right"):
        return LEFT if instr.side == "left" else RIGHT
    if instr.kind == "keep" and instr.side in ("left", "right"):
        return KEEP_LEFT if instr.side == "left" else KEEP_RIGHT
    return UTURN


def maneuver(instr: TurnInstr | None, traveled_m: float = 0.0) -> tuple[float, str, str] | None:
    """指示 → allManeuvers 的一筆 (distance, type, modifier)；沒有指示、讀不到距離、或已經開過頭 → None。"""
    code = valhalla_code(instr)
    if code is None:
        return None
    dist = float(instr.dist_m) - float(traveled_m)
    if dist < 0:
        return None
    return (dist, *_MANEUVER[code])


def navigation_vector(instr: TurnInstr | None, traveled_m: float = 0.0) -> np.ndarray:
    """模型實際收到的 `navigation`（47 維 float32），和 modeld（補丁 0006）從同一則訊息算出來的相同。"""
    v = np.zeros(NAV_LEN, dtype=np.float32)
    m = maneuver(instr, traveled_m)
    if m is not None:
        v[valhalla_code(instr)] = 1.0
        v[-1] = m[0] / 100.0
    return v


def nav_instruction(instr: TurnInstr | None, traveled_m: float = 0.0):
    """cereal `navInstruction`（valid = True）。沒有動作時 allManeuvers 是空的 → modeld 立刻改填 0，不必等逾時。"""
    from openpilot.cereal import messaging

    msg = messaging.new_message("navInstruction", valid=True)
    ni = msg.navInstruction
    m = maneuver(instr, traveled_m)
    if m is None:
        return msg
    dist, typ, mod = m
    ni.maneuverPrimaryText = _TEXT[valhalla_code(instr)]
    ni.maneuverDistance = dist
    ni.maneuverType = typ
    ni.maneuverModifier = mod
    ni.allManeuvers = [{"distance": dist, "type": typ, "modifier": mod}]
    return msg
