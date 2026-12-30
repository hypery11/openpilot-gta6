#!/usr/bin/env bash
# Stop all of openpilot (the manager and the processes it manages; they are in
# different process groups, so killing only the manager leaves children behind)
set -uo pipefail
# shellcheck source=../scripts/op_running.sh
source "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/scripts/op_running.sh"
pids=$(pgrep -f "$OP_ANY" || true)
if [ -z "$pids" ]; then echo "[stop_op] openpilot is not running"; exit 0; fi
# A whole group only when openpilot leads it. The manager's outer process is in the group of the script or terminal that started it:
# that one is stopped alone
targets=$(for p in $pids; do
  g=$(ps -o pgid= -p "$p" 2>/dev/null | tr -d ' ')
  if [ -n "$g" ] && echo "$pids" | grep -qx "$g"; then echo "-$g"; else echo "$p"; fi
done | sort -u)
echo "[stop_op] stopping: $(echo $targets | tr '\n' ' ')"
for x in $targets; do kill -TERM -- "$x" 2>/dev/null || true; done
for _ in $(seq 1 20); do
  sleep 0.5
  pgrep -f "$OP_ANY" >/dev/null || { echo "[stop_op] stopped"; exit 0; }
done
echo "[stop_op] still running after 10 s -> SIGKILL"
for x in $targets; do kill -KILL -- "$x" 2>/dev/null || true; done
for p in $(pgrep -f "$OP_ANY"); do kill -KILL "$p" 2>/dev/null || true; done
sleep 1
pgrep -f "$OP_ANY" >/dev/null && { echo "[stop_op] FAILED to stop openpilot" >&2; exit 1; }
echo "[stop_op] stopped"
