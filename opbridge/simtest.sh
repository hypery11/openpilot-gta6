#!/usr/bin/env bash
# Simulator closed-loop regression test: openpilot (profile) + simulator → opbridge runs
# N seconds → score against ground truth (opbridge/simeval.py) → shut everything down
#
#   opbridge/simtest.sh simgta-vcam                      # defaults: e2e 0, 120 s, 6 NPCs, cruise 50
#   opbridge/simtest.sh simgta-vcam --e2e 3 --duration 150 -- --ego-boxes gta
#   (args after -- go straight to opbridge/run.sh)
# Refuses if openpilot or the simulator is already running (one
# set at a time). Results: logs/opbridge_* (run.jsonl + gt.jsonl).
set -euo pipefail
set -m  # each background job gets its own process group → shut down whole groups at the end (no leftover manager children)
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PROFILE="${1:?usage: opbridge/simtest.sh <sim profile> [--e2e N] [--duration S] [--npc N] [--seed N] [--cruise KPH] [-- run.py args]}"
shift
E2E=0 DUR=120 NPC=6 SEED=0 CRUISE=50 SIM_EXTRA=""
while [ $# -gt 0 ]; do
  case "$1" in
    --e2e) E2E="$2"; shift 2 ;;
    --duration) DUR="$2"; shift 2 ;;
    --npc) NPC="$2"; shift 2 ;;
    --seed) SEED="$2"; shift 2 ;;
    --cruise) CRUISE="$2"; shift 2 ;;
    # extra simulator args (e.g. --camera chase:h=3.1,back=9.6,pitch=10.3 to test geometry error)
    --sim-args) SIM_EXTRA="$2"; shift 2 ;;
    --) shift; break ;;
    *) echo "unknown option $1" >&2; exit 2 ;;
  esac
done
# shellcheck source=../scripts/op_running.sh
source "$ROOT/scripts/op_running.sh"
if pgrep -f "$OP_ANY" >/dev/null; then
  echo "[simtest] openpilot is already running: stop it first (opbridge/stop_op.sh)" >&2; exit 1
fi
if pgrep -f "opgta6.sim" >/dev/null; then
  echo "[simtest] a simulator is already running: stop it first" >&2; exit 1
fi
# Without the detector there is no emergency braking and the bridge refuses to engage: a whole run at 0 km/h, "engaged 0 %"
if ! ls "$ROOT"/models/yolo/*.mlpackage >/dev/null 2>&1 && [[ " $* " != *" --aeb off "* ]]; then
  echo "[simtest] models/yolo is missing, openpilot would not engage: run scripts/setup_mac.sh, or uv run python tools/export_yolo_coreml.py" >&2; exit 1
fi
# Same driving model as on the console: big when it is installed (it reacts differently from the small one). OPGTA6_MODEL wins
# shellcheck source=../scripts/opdir.sh
source "$ROOT/scripts/opdir.sh"
case "$OP" in /Volumes/opdev/*) "$ROOT/scripts/opdev_mount.sh" >/dev/null ;; esac
if [ -z "${OPGTA6_MODEL:-}" ]; then
  OPGTA6_MODEL=small
  [ -f "$OP/openpilot/selfdrive/modeld/models/driving_tinygrad.big.pkl" ] && OPGTA6_MODEL=big
fi
export OPGTA6_MODEL
OUT="$(mktemp -d "${TMPDIR:-/tmp}/simtest.XXXXXX")"
OPGTA6_E2E_LONG="$E2E" OPGTA6_PROFILE="$PROFILE" "$ROOT/opbridge/launch_op.sh" > "$OUT/op.log" 2>&1 &
OP_PID=$!
# shellcheck disable=SC2086
"$ROOT/opbridge/sim.sh" "$PROFILE" --npc "$NPC" --seed "$SEED" --duration $((DUR + 300)) --quiet $SIM_EXTRA > "$OUT/sim.log" 2>&1 &
SIM_PID=$!
cleanup() {
  kill -TERM -- "-$OP_PID" "-$SIM_PID" 2>/dev/null || true
  wait 2>/dev/null || true
  "$ROOT/opbridge/stop_op.sh" >/dev/null || true  # manager's children are in another process group
}
trap cleanup EXIT
for _ in $(seq 1 180); do
  grep -q "openpilot longitudinal on" "$OUT/op.log" 2>/dev/null && break
  sleep 0.5
done
grep -q "openpilot longitudinal on" "$OUT/op.log" || { echo "[simtest] openpilot did not start (see $OUT/op.log)" >&2; exit 1; }
sleep 3
echo "[simtest] profile $PROFILE, model $OPGTA6_MODEL, e2e $E2E, ${DUR} s, cruise $CRUISE, sim extra '$SIM_EXTRA', run.py $* (logs $OUT)"
"$ROOT/opbridge/run.sh" --live --drive --cruise-kph "$CRUISE" --throttle-max 0.8 --engage-gate off --engage-delay-s 1.0 \
  --duration-s "$DUR" "$@" > "$OUT/run.log" 2>&1 || echo "[simtest] run.py exited non-zero (see $OUT/run.log)" >&2
D="$(ls -td "$ROOT"/logs/opbridge_* | sed -n 1p)"
echo "[simtest] $D"
python3 "$ROOT/opbridge/simeval.py" "$D"
