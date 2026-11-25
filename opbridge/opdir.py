"""Where the patched openpilot checkout lives.

$OPENPILOT_DIR wins. Otherwise /Volumes/opdev/openpilot (scripts/opdev_mount.sh: a disk image for projects
whose own path contains spaces, which openpilot's build scripts do not handle), then ~/openpilot.
scripts/setup_openpilot.sh creates the checkout. The shell scripts use the same order (scripts/opdir.sh).
"""

from __future__ import annotations

import os
from pathlib import Path

CANDIDATES = (Path("/Volumes/opdev/openpilot"), Path.home() / "openpilot")


def openpilot_dir() -> Path:
    env = os.environ.get("OPENPILOT_DIR")
    if env:
        return Path(env).expanduser()
    for p in CANDIDATES:
        if (p / "openpilot").is_dir():
            return p
    return CANDIDATES[-1]
