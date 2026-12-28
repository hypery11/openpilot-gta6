#!/usr/bin/env bash
# Start full openpilot (manager) for GTA6: PC simulation mode, fake 2022 Civic, openpilot-gta6 patch params.
# Follows openpilot/tools/sim/launch_openpilot.sh; frames come in from opbridge/run.py over VisionIPC.
#
# Usage: opbridge/launch_op.sh (Ctrl-C to stop; profiles in opbridge/profiles.py, default
#                                     gta-vcam; OPGTA6_PROFILE=gta is the old direct feed)
# Camera geometry (OPGTA6_PC_FOCAL, OPGTA6_PITCH_DEG, OPGTA6_RADAR_TO_CAMERA, OPGTA6_LEAD_MIN_X) always comes from the
# profile and is written to ~/.config/openpilot-gta6/op_profile.json; run.py checks that both sides match.
# Other env var overrides: OPGTA6_STEER_DELAY, OPGTA6_LONG_DELAY, OPGTA6_E2E_LONG, OPGTA6_YAW_DEG
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
# Only one openpilot at a time (two would fight over the same msgq / VisionIPC)
if pgrep -f "openpilot/system/manager/manager.py|openpilot\.(selfdrive|system|common|tools)\." >/dev/null; then
  echo "[launch_op] openpilot is already running: stop it first with opbridge/stop_op.sh" >&2
  exit 1
fi
# shellcheck source=../scripts/opdir.sh
source "$ROOT/scripts/opdir.sh"
case "$OP" in /Volumes/opdev/*) "$ROOT/scripts/opdev_mount.sh" >/dev/null ;; esac
# shellcheck disable=SC1091
source "$OP/.venv/bin/activate"

export PASSIVE="0" NOBOARD="1" SIMULATION="1" SKIP_FW_QUERY="1" FINGERPRINT="HONDA_CIVIC_2022"
export BLOCK="${BLOCK:-},camerad,loggerd,encoderd,micd,logmessaged,manage_athenad,ui"
# No chimes on this computer, whichever script starts openpilot (test runs): touch ~/.config/openpilot-gta6/no_sound
if [ -e "$HOME/.config/openpilot-gta6/no_sound" ]; then BLOCK="$BLOCK,soundd"; fi
# openpilot only goes onroad with > 2 % free space where it logs (hardwared "free_space", default ~/.comma on the
# system disk). loggerd is blocked, so nothing is written there: measure this drive instead (2026-12-23 D172: system
# disk at 1.6 % free -> "Startup blocked", no output from openpilot, run ended with exit 6)
export LOG_ROOT="${LOG_ROOT:-$ROOT/.cache/op_realdata}"
mkdir -p "$LOG_ROOT" || exit 1
# Camera geometry comes from the profile (gta: focal 1371, pitch down 9.3°,
# camera to car front 12.25 m, a "lead" straight ahead within 14.25 m = own car)
PROFILE="${OPGTA6_PROFILE:-gta-vcam}"
for v in OPGTA6_PC_FOCAL OPGTA6_PITCH_DEG OPGTA6_RADAR_TO_CAMERA OPGTA6_LEAD_MIN_X; do
  if [ -n "${!v:-}" ]; then echo "[launch_op] ignoring $v=${!v}: camera geometry comes from profile $PROFILE" >&2; unset "$v"; fi
done
eval "$(cd "$ROOT" && python -m opbridge.profiles env "$PROFILE")"
echo "[launch_op] profile $PROFILE: focal $OPGTA6_PC_FOCAL, pitch $OPGTA6_PITCH_DEG, radar_to_camera $OPGTA6_RADAR_TO_CAMERA, lead_min_x $OPGTA6_LEAD_MIN_X"
# Delay: lagd only learns above 50 mph and caps at 0.65 s -> not usable here; published value = steerActuatorDelay + 0.2.
# openpilot 1.0 asks the model for the turn at lateralDelay + 0.075 s. Measured in GTA6 (2026-12-28, 158 recorded drives):
# the car really turns 0.76 s after the stick -> 0.55 (the old 0.8 asked for the turn 1.075 s ahead).
# Per-profile value (opbridge/profiles.py steer_delay_s: GTA 0.55, simulator 0.30); an explicit OPGTA6_STEER_DELAY wins
export OPGTA6_STEER_DELAY="${OPGTA6_STEER_DELAY:-${OPGTA6_STEER_DELAY_PROFILE:-0.55}}"
echo "[launch_op] steer actuator delay ${OPGTA6_STEER_DELAY} s (published lateral delay = +0.2 s)"
export OPGTA6_LONG_DELAY="${OPGTA6_LONG_DELAY:-0.5}"
# Lateral limits (patches/0009): openpilot follows ISO and caps lateral accel at 3 m/s² and lateral jerk at 5 m/s³
# (about 75 m minimum radius at 54 km/h, 0.6 s to full lock). GTA cars grip far better →
# OPGTA6_STYLE=aggressive (with run.py --style aggressive) relaxes this to 6 m/s², 15 m/s³;
# the "excessive actuation" threshold moves up with it to 2× the lateral accel
# limit. OPGTA6_MAX_LAT_ACCEL / OPGTA6_MAX_LAT_JERK can also be set directly
if [ "${OPGTA6_STYLE:-normal}" = aggressive ]; then
  export OPGTA6_MAX_LAT_ACCEL="${OPGTA6_MAX_LAT_ACCEL:-6.0}" OPGTA6_MAX_LAT_JERK="${OPGTA6_MAX_LAT_JERK:-15.0}"
fi
echo "[launch_op] lateral limits: ${OPGTA6_MAX_LAT_ACCEL:-3.0} m/s^2, jerk ${OPGTA6_MAX_LAT_JERK:-5.0} m/s^3 (style ${OPGTA6_STYLE:-normal})"
# e2e longitudinal: 0 = off (MPC + cruise, default; at night the model
# keeps asking to slow down while moving in the chase view → stop-and-go);
# 2 = used while moving; when stopped, only joins in on a clear stop (use in daytime to stop at red lights)
export OPGTA6_E2E_LONG="${OPGTA6_E2E_LONG:-0}"
# False-lead veto (patches/0007 + opbridge/leadveto.py): run.py confirms vision
# leads with YOLO; unconfirmed seam false leads are written to this file
export OPGTA6_LEAD_VETO_FILE="${OPGTA6_LEAD_VETO_FILE:-/tmp/opgta6_lead_veto}"

# Driving model: small = the pinned openpilot's built-in model (34M); big = comma's chestnut-class model (382M, compiled
# to Metal with the same tinygrad, about 32 ms per frame on a Mac). Same input/output format; modeld
# reads output slices from the pkl metadata, so only the file is swapped (APFS clone, instant).
# Model files: $MD/driving_tinygrad.{small,big,springbok}.pkl (the last two: downloaded, checked and compiled by
# scripts/setup_openpilot.sh --big / --springbok)
export OPGTA6_MODEL="${OPGTA6_MODEL:-small}"
MD="$OP/openpilot/selfdrive/modeld/models"
# Any other name = a self-built model file driving_tinygrad.<name>.pkl
case "$OPGTA6_MODEL" in *[!A-Za-z0-9_-]*|"") echo "[launch_op] OPGTA6_MODEL must be small, big, springbok or a name of driving_tinygrad.<name>.pkl" >&2; exit 1 ;; esac
[ -f "$MD/driving_tinygrad.small.pkl" ] || cp -c "$MD/driving_tinygrad.pkl" "$MD/driving_tinygrad.small.pkl"
[ -f "$MD/driving_tinygrad.$OPGTA6_MODEL.pkl" ] || { echo "[launch_op] missing $MD/driving_tinygrad.$OPGTA6_MODEL.pkl" >&2; exit 1; }
cp -c "$MD/driving_tinygrad.$OPGTA6_MODEL.pkl" "$MD/driving_tinygrad.pkl"
echo "[launch_op] driving model: $OPGTA6_MODEL ($(du -h "$MD/driving_tinygrad.pkl" | cut -f1))"

cd "$OP"
python "$ROOT/opbridge/params.py" --pitch-deg "$OPGTA6_PITCH_DEG" --yaw-deg "${OPGTA6_YAW_DEG:-0}"
# Our patches touch runtime code: run it once with real messages first and
# refuse to start if it crashes (manager does not restart a crashed plannerd)
SIMULATION=1 python "$ROOT/opbridge/op_smoke.py" || exit 1
(cd "$ROOT" && python -m opbridge.profiles write-state "$PROFILE" $$)  # manager keeps this PID after exec
cd "$OP/openpilot/system/manager"
# Started with "&" from a script, everything below would ignore SIGINT, which is how the manager stops its processes: each one then
# costs 5 s until SIGKILL, about 60 s after every drive (2026-12-19). bash cannot undo an inherited "ignore", perl can.
exec perl -e '$SIG{INT} = "DEFAULT"; exec @ARGV or die "cannot start $ARGV[0]: $!\n"' ./manager.py
