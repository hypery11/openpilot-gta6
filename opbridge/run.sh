#!/usr/bin/env bash
# 在 openpilot 的 venv 裡跑 opbridge/run.py（GTA6 ⇄ openpilot 轉接器）。參數見 run.py --help。
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
# shellcheck source=../scripts/opdir.sh
source "$ROOT/scripts/opdir.sh"
if [ "$OP" = /Volumes/opdev/openpilot ]; then "$ROOT/scripts/opdev_mount.sh" >/dev/null; fi
# shellcheck disable=SC1091
source "$OP/.venv/bin/activate"
export PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}"
exec python "$ROOT/opbridge/run.py" "$@"
