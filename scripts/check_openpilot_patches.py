#!/usr/bin/env python3
"""Check that an openpilot checkout contains exactly opbridge/patches (nothing missing, nothing extra in the patched
files). Copies the patched files to a temporary folder and reverses every patch in order, last one first.

  uv run python scripts/check_openpilot_patches.py              # $OPENPILOT_DIR or the default checkout
  uv run python scripts/check_openpilot_patches.py /path/to/openpilot

Use it after editing a patch: change the patch and your checkout together, then run this.
"""

from __future__ import annotations

import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PATCHES = ROOT / "opbridge" / "patches"


def patch_set() -> list[tuple[str, str]]:
    """(sub-repository, patch file) in the order scripts/setup_openpilot.sh applies them."""
    text = (ROOT / "scripts" / "setup_openpilot.sh").read_text()
    block = text[text.index("PATCH_SET=("):]
    block = block[:block.index(")")]
    return [tuple(m) for m in re.findall(r'"([^":]+):([^"]+\.patch)"', block)]


def openpilot_dir(argv: list[str]) -> Path:
    if len(argv) > 1:
        return Path(argv[1]).expanduser()
    out = subprocess.run(["bash", "-c", f"source '{ROOT}/scripts/opdir.sh' >/dev/null 2>&1; echo \"$OP\""],
                         capture_output=True, text=True).stdout.strip()
    return Path(out)


def main(argv: list[str]) -> int:
    op = openpilot_dir(argv)
    if not (op / "openpilot").is_dir():
        print(f"no openpilot checkout at {op} (give the path, or set OPENPILOT_DIR)")
        return 2
    entries = patch_set()
    with tempfile.TemporaryDirectory(dir=ROOT / ".cache" if (ROOT / ".cache").is_dir() else None) as tmp:
        tmp = Path(tmp)
        for sub, name in entries:
            for f in re.findall(r"^\+\+\+ b/(.+)$", (PATCHES / name).read_text(), re.M):
                src = op / sub / f
                if src.exists():
                    dst = tmp / sub / f
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(src, dst)
        ok = True
        for sub, name in reversed(entries):
            (tmp / sub).mkdir(parents=True, exist_ok=True)
            r = subprocess.run(["git", "apply", "--reverse", str(PATCHES / name)], cwd=tmp / sub, capture_output=True,
                               text=True)
            first = r.stderr.strip().splitlines()[0] if r.stderr.strip() else ""
            print(("ok    " if r.returncode == 0 else "FAIL  ") + name + ("" if r.returncode == 0 else f": {first}"))
            ok &= r.returncode == 0
    print("the checkout matches opbridge/patches" if ok else "the checkout does not match opbridge/patches")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv))
