#!/usr/bin/env bash
# Start the built-in simulator with the profile's camera geometry
# and ports (pairs with OPGTA6_PROFILE=... opbridge/launch_op.sh)
# Usage: opbridge/sim.sh simgta-vcam [--npc 6 --duration 1800 ...other opgta6.sim args]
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
