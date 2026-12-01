#!/usr/bin/env bash
# Keep rpbridge running: reconnect automatically when the stream drops (PS5 ended Remote Play, temporarily in use, went to sleep…);
# --wake first wakes a PS5 in standby. The bridge has a built-in keep-awake (--keepalive-s: by default nudges the left stick after 180 s without input).
#
# Usage: scripts/run_bridge.sh [extra arguments for rpbridge run…]
#   OPGTA6_ALLOW_BUTTONS=0x48ff  buttons self-driving may use (default: △ × ○ □ d-pad R3 touchpad; not Options/PS)
# Stop: Ctrl-C, or kill this script's PID (it first asks rpbridge to exit cleanly and send a neutral state)
set -u
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
# shellcheck source=rpbridge_bin.sh
source "$ROOT/scripts/rpbridge_bin.sh"
BIN="$RPBRIDGE_BIN"
if [ -z "$BIN" ]; then
	echo "[run_bridge] rpbridge is not built yet: run $RPBRIDGE_BUILD (or set RPBRIDGE=/path/to/rpbridge)" >&2
	exit 1
fi
BUTTONS="${OPGTA6_ALLOW_BUTTONS:-0x48ff}"
child=""
stop() {
	[ -n "$child" ] && kill -INT "$child" 2>/dev/null && wait "$child" 2>/dev/null
	exit 0
}
trap stop INT TERM
# Backoff: a login passcode prompt (exit 4) waits for the user to log in on the console or write login_pin -> retry every 60 s
# (each try is just a session request and sends no passcode; every 3 s was too frequent, and backing off up to 600 s made the user wait too long after logging in);
# for other errors, if the connection lasted under 30 s, double the wait (3 → 6 → … → 60 s); after streaming normally for a while, a drop goes back to 3 s.
delay=3
pin_delay=60
while true; do
	t0=$(date +%s)
	"$BIN" run --wake --allow-buttons "$BUTTONS" "$@" &
	child=$!
	wait "$child"
	code=$?
	child=""
	lived=$(( $(date +%s) - t0 ))
	if [ "$code" -eq 4 ]; then
		wait_s=$pin_delay
		echo "[run_bridge] $(date '+%H:%M:%S') PS5 wants the console login passcode (not configured): retrying in ${wait_s} s" >&2
	else
		pin_delay=60
		if [ "$lived" -lt 30 ]; then
			wait_s=$delay
			delay=$(( delay * 2 > 60 ? 60 : delay * 2 ))
		else
			delay=3
			wait_s=3
		fi
		echo "[run_bridge] $(date '+%H:%M:%S') rpbridge exited ($code) after ${lived} s; reconnecting in ${wait_s} s" >&2
	fi
	sleep "$wait_s" &
	child=$!
	wait "$child"
	child=""
done
