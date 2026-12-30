# shellcheck shell=bash
# Sourced by the scripts that start, stop or need openpilot: how its processes show up in the process list (for pgrep -f).
# The manager is started as ./manager.py in its own folder, so its full path is not in the command line.
OP_MANAGER='[Pp]ython[0-9.]* (\./|[^ ]*openpilot/system/manager/)manager\.py'
OP_ANY="$OP_MANAGER|openpilot\\.(selfdrive|system|common|tools)\\."
