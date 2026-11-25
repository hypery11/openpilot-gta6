"""使用者的設定與狀態檔放在哪：$OPGTA6_CONFIG_DIR，沒設 → ~/.config/openpilot-gta6/。

  op_profile.json    opbridge/launch_op.sh 啟動的 profile（run.py 檢查兩邊一致）
  speed_scale.json   導航距離校正出來的車速比例

主機的配對檔不在這裡：那是 rpbridge 的，放在 ~/.config/rpbridge/。
"""

from __future__ import annotations

import os
from pathlib import Path


def config_dir() -> Path:
    return Path(os.environ.get("OPGTA6_CONFIG_DIR") or "~/.config/openpilot-gta6").expanduser()
