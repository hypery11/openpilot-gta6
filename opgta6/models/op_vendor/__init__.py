"""Minimal helpers copied from openpilot / tinygrad (all MIT License).

Source versions
---------------
- commaai/openpilot @ b1a662033f5ec5507b61be47322fa30e1504d8d8 (master, 2026-11-17)
  Copyright (c) 2018, Comma.ai, Inc.; full license text in LICENSE.
- tinygrad/tinygrad @ ec91b74b5b6b0fc924b72d3f27689679ca2438b9 (the submodule openpilot pins, 2026-11-02)
  Copyright (c) 2024, the tiny corp; full license text in LICENSE.tinygrad.

File map
--------
| This directory | Upstream | Changes |
|---|---|---|
| constants.py | openpilot/selfdrive/modeld/constants.py | none |
| parse_model_outputs.py | openpilot/selfdrive/modeld/parse_model_outputs.py | import paths |
| drive_helpers.py | openpilot/selfdrive/controls/lib/drive_helpers.py | two imports replaced by equal-valued constants |
| nv12_info.py | openpilot/system/camerad/cameras/nv12_info.py | none |
| transformations/transformations.py | openpilot/common/transformations/transformations.py | none |
| transformations/orientation.py | openpilot/common/transformations/orientation.py | import paths |
| transformations/camera.py | openpilot/common/transformations/camera.py | import paths |
| transformations/model.py | openpilot/common/transformations/model.py | import paths |
| modeld_helpers.py | get_action_from_model from modeld.py, confidence score from fill_model_msg.py | capnp removed, logic unchanged |
| warp.py | tinygrad examples/openpilot/compile_warp.py | tinygrad Tensor -> numpy, algorithm unchanged |

These files are kept identical to upstream so later openpilot updates are easy to compare; the project's own logic lives in opgta6/models/op_*.py.
"""

OPENPILOT_COMMIT = "b1a662033f5ec5507b61be47322fa30e1504d8d8"
TINYGRAD_COMMIT = "ec91b74b5b6b0fc924b72d3f27689679ca2438b9"
