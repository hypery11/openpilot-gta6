#!/usr/bin/env bash
# "Assist mode": openpilot plus the compat layer wait in the background; double-press Create on a physical controller (a DualSense connected to the Mac) to turn on self-driving.
#
#   scripts/assist.sh                    # default cruise 50 km/h (25 km/h on unmarked roads)
#   scripts/assist.sh --cruise-kph 50    # other arguments go straight to opbridge/run.py
#
# On: double-press Create (within 0.6 s). Off: double-press again, or brake or steer (for more than 0.25 s) -> control returns to you immediately.
# Throttle alone does not turn it off: rpbridge adds your throttle on top (speeds up while openpilot keeps steering; openpilot behaves the same way).
# While on: openpilot lane keeping, the car's own AEB, turns and lane changes from the game GPS, hold-R3 reversing when stuck;
# on unmarked roads it still follows the model path, limited to 25 km/h (--unmarked-kph).
# Requires: rpbridge running (scripts/run_bridge.sh; Create is intercepted by default and not passed to the PS5), openpilot running with gta-vcam
#      (opbridge/launch_op.sh; this script checks). Video and HUD: tools/rp_view.py (http://<mac>:8080).
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
STATE="${OPGTA6_CONFIG_DIR:-$HOME/.config/openpilot-gta6}/op_profile.json"
# shellcheck source=op_running.sh
source "$ROOT/scripts/op_running.sh"
if ! pgrep -f "$OP_MANAGER" >/dev/null; then
  echo "[assist] openpilot is not running: start it first, e.g. OPGTA6_MODEL=big OPGTA6_E2E_LONG=3 opbridge/launch_op.sh" >&2
  exit 1
fi
profile=$(python3 -c "import json,sys; print(json.load(open(sys.argv[1]))['profile'])" "$STATE" 2>/dev/null || echo "?")
if [ "$profile" != "gta-vcam" ]; then
  echo "[assist] openpilot runs profile '$profile', expected gta-vcam (opbridge/stop_op.sh, then OPGTA6_E2E_LONG=3 opbridge/launch_op.sh)" >&2
  exit 1
fi
# 50 km/h: measured 2026-11-20 over 180 s: 98% engaged, median lane-centering error 0.32 m (p90 0.6 m), smooth steering.
# At 70 km/h it runs red lights in the city (openpilot slows, then cruise pulls it back up); do not go higher until red-light handling is done
exec "$ROOT/opbridge/run.sh" --live --drive --arm gesture --engage-gate off --engage-delay-s 1.0 \
  --cruise-kph 50 --throttle-max 0.75 --duration-s 0 "$@"
