#!/usr/bin/env bash
# Stop all of openpilot (the manager and the processes it manages; they are in
# different process groups, so killing only the manager leaves children behind)
set -uo pipefail
pids=$(pgrep -f "openpilot/system/manager/manager.py|openpilot\.(selfdrive|system|common|tools)\." || true)
if [ -z "$pids" ]; then echo "[stop_op] openpilot is not running"; exit 0; fi
pgids=$(for p in $pids; do ps -o pgid= -p "$p" 2>/dev/null; done | tr -d ' ' | sort -u)
echo "[stop_op] stopping process groups: $(echo $pgids | tr '\n' ' ')"
for g in $pgids; do kill -TERM -- "-$g" 2>/dev/null || true; done
for _ in $(seq 1 20); do
  sleep 0.5
  pgrep -f "openpilot/system/manager/manager.py|openpilot\.(selfdrive|system|common|tools)\." >/dev/null || { echo "[stop_op] stopped"; exit 0; }
done
echo "[stop_op] still running after 10 s -> SIGKILL"
for g in $pgids; do kill -KILL -- "-$g" 2>/dev/null || true; done
pkill -KILL -f "openpilot/system/manager/manager.py|openpilot\.(selfdrive|system|common|tools)\." 2>/dev/null || true
sleep 1
pgrep -f "openpilot/system/manager/manager.py|openpilot\.(selfdrive|system|common|tools)\." >/dev/null && { echo "[stop_op] FAILED to stop openpilot" >&2; exit 1; }
echo "[stop_op] stopped"
