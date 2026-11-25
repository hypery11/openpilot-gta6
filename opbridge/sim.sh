#!/usr/bin/env bash
# 用 profile 的鏡頭幾何與埠啟動內建模擬器（和 OPGTA6_PROFILE=... opbridge/launch_op.sh 配對）
# 用法：opbridge/sim.sh simgta-vcam [--npc 6 --duration 1800 ...其他 opgta6.sim 參數]
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
# shellcheck source=../scripts/opdir.sh
source "$ROOT/scripts/opdir.sh"
PROFILE="${1:?usage: opbridge/sim.sh <profile> [opgta6.sim args]}"
shift
cd "$ROOT"
ARGS="$("$OP/.venv/bin/python" -m opbridge.profiles sim-args "$PROFILE")"
echo "[sim.sh] profile $PROFILE: opgta6.sim $ARGS $*"
# shellcheck disable=SC2086
exec uv run python -m opgta6.sim $ARGS "$@"
