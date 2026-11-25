"""從 openpilot / tinygrad 複製來的最小輔助程式（皆為 MIT License）。

來源版本
--------
- commaai/openpilot @ b1a662033f5ec5507b61be47322fa30e1504d8d8（master，2026-11-17）
  Copyright (c) 2018, Comma.ai, Inc.，授權全文見 LICENSE。
- tinygrad/tinygrad @ ec91b74b5b6b0fc924b72d3f27689679ca2438b9（openpilot 釘選的 submodule，2026-11-02）
  Copyright (c) 2024, the tiny corp，授權全文見 LICENSE.tinygrad。

檔案對照
--------
| 本目錄 | 上游 | 修改 |
|---|---|---|
| constants.py | openpilot/selfdrive/modeld/constants.py | 無 |
| parse_model_outputs.py | openpilot/selfdrive/modeld/parse_model_outputs.py | import 路徑 |
| drive_helpers.py | openpilot/selfdrive/controls/lib/drive_helpers.py | 兩行 import 換成同值常數 |
| nv12_info.py | openpilot/system/camerad/cameras/nv12_info.py | 無 |
| transformations/transformations.py | openpilot/common/transformations/transformations.py | 無 |
| transformations/orientation.py | openpilot/common/transformations/orientation.py | import 路徑 |
| transformations/camera.py | openpilot/common/transformations/camera.py | import 路徑 |
| transformations/model.py | openpilot/common/transformations/model.py | import 路徑 |
| modeld_helpers.py | modeld.py 的 get_action_from_model、fill_model_msg.py 的信心分數 | 拿掉 capnp，邏輯不變 |
| warp.py | tinygrad examples/openpilot/compile_warp.py | tinygrad Tensor → numpy，演算法不變 |

這些檔案保持與上游一致，方便日後對照 openpilot 更新；專案自己的邏輯放在 c4g/models/op_*.py。
"""

OPENPILOT_COMMIT = "b1a662033f5ec5507b61be47322fa30e1504d8d8"
TINYGRAD_COMMIT = "ec91b74b5b6b0fc924b72d3f27689679ca2438b9"
