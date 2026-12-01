#!/usr/bin/env python3
"""Game GPS instruction (TurnInstr from opbridge/navinstr.py) →
the `navigation` input of comma's N16 navigation driving model.

The N16 nav model (openpilot `nav-model-integration` branch, HF `96244b1f…/12800`) has two more inputs than the big model:
- `navigation`: 47 dims = one-hot of the next Valhalla maneuver (46 classes) + distance to that maneuver / 100 (meters);
- `nav_map`: 256×256 route map (currently filled with 0).

Channel: run.py publishes it as cereal `navInstruction` (`allManeuvers` holds only this one maneuver); openpilot patch 0006
makes modeld subscribe to it when the loaded model has a navigation input, convert it to 47 dims with the branch's original
`navigation_input()`, and treat messages older than OPGTA6_NAV_TIMEOUT (1 s) as no instruction (all 0). Models without a
navigation input (small, big) are not affected at all.

  TurnInstr(side, dist_m, kind)      allManeuvers (type, modifier)    Valhalla code
  turn  left                          turn / left                      15 (left)
  turn  right                         turn / right                     10 (right)
  keep  left                          fork / left                      24 (stay left)
  keep  right                         fork / right                     23 (stay right)
  other (U-turn, straight, unclear…)  turn / uturn                     13 (U-turn)
  no instruction box, or no distance  (no maneuver)                    all 0

Not sent when the distance is unreadable: a maneuver at distance 0 means "turn now", which is exactly the "turns the
moment it gets it and drives onto the sidewalk" case seen when the turn intent came from the turn signal.

Usage in run.py (publish the latest instruction at 10 Hz; traveled_m = distance driven since the OCR; modeld only adds the
message's own delay):

  pm = messaging.PubMaster(["navInstruction"])
  pm.send("navInstruction", nav_instruction(instr, traveled_m=v * (now - t_ocr)))
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from opbridge.navinstr import TurnInstr

VALHALLA_COMMAND_COUNT = 46  # one-hot length; dim 47 is distance / 100
NAV_LEN = VALHALLA_COMMAND_COUNT + 1
LEFT, RIGHT, KEEP_LEFT, KEEP_RIGHT, UTURN = 15, 10, 24, 23, 13

# Maneuver → (type, modifier) of navInstruction.allManeuvers: openpilot's valhalla_type() maps them back to the codes above
_MANEUVER = {LEFT: ("turn", "left"), RIGHT: ("turn", "right"), KEEP_LEFT: ("fork", "left"),
             KEEP_RIGHT: ("fork", "right"), UTURN: ("turn", "uturn")}
_TEXT = {LEFT: "Turn left", RIGHT: "Turn right", KEEP_LEFT: "Keep left", KEEP_RIGHT: "Keep right", UTURN: "Make a U-turn"}


def valhalla_code(instr: TurnInstr | None) -> int | None:
    """Instruction → Valhalla maneuver code; no instruction or unreadable distance → None."""
    if instr is None or instr.dist_m is None or not math.isfinite(instr.dist_m):
        return None
    if instr.kind == "turn" and instr.side in ("left", "right"):
        return LEFT if instr.side == "left" else RIGHT
    if instr.kind == "keep" and instr.side in ("left", "right"):
        return KEEP_LEFT if instr.side == "left" else KEEP_RIGHT
    return UTURN


def maneuver(instr: TurnInstr | None, traveled_m: float = 0.0) -> tuple[float, str, str] | None:
    """Instruction → one allManeuvers entry (distance, type, modifier); no instruction, unreadable distance, or already
    passed → None."""
    code = valhalla_code(instr)
    if code is None:
        return None
    dist = float(instr.dist_m) - float(traveled_m)
    if dist < 0:
        return None
    return (dist, *_MANEUVER[code])


def navigation_vector(instr: TurnInstr | None, traveled_m: float = 0.0) -> np.ndarray:
    """The `navigation` the model actually receives (47-dim float32), identical to what modeld (patch 0006) computes
    from the same message."""
    v = np.zeros(NAV_LEN, dtype=np.float32)
    m = maneuver(instr, traveled_m)
    if m is not None:
        v[valhalla_code(instr)] = 1.0
        v[-1] = m[0] / 100.0
    return v


def nav_instruction(instr: TurnInstr | None, traveled_m: float = 0.0):
    """cereal `navInstruction` (valid = True). With no maneuver allManeuvers is empty → modeld fills 0 at once without
    waiting for the timeout."""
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
