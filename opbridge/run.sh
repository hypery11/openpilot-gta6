#!/usr/bin/env bash
# Run opbridge/run.py (the GTA6 ⇄ openpilot adapter) in openpilot's venv. See run.py --help for arguments.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
# shellcheck source=../scripts/opdir.sh
source "$ROOT/scripts/opdir.sh"
if [ "$OP" = /Volumes/opdev/openpilot ]; then "$ROOT/scripts/opdev_mount.sh" >/dev/null; fi
# shellcheck disable=SC1091
source "$OP/.venv/bin/activate"
export PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}"
exec python "$ROOT/opbridge/run.py" "$@"
