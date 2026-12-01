"""Where user settings and state files live: $OPGTA6_CONFIG_DIR, or ~/.config/openpilot-gta6/ if unset.

  op_profile.json    profile started by opbridge/launch_op.sh (run.py checks that both sides match)
  speed_scale.json   speed scale calibrated from navigation distance

The console pairing file is not here: it belongs to rpbridge and lives in ~/.config/rpbridge/.
"""

from __future__ import annotations

import os
from pathlib import Path


def config_dir() -> Path:
    return Path(os.environ.get("OPGTA6_CONFIG_DIR") or "~/.config/openpilot-gta6").expanduser()
