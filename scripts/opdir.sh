# shellcheck shell=bash
# Sourced by the launch scripts: sets OP to the patched openpilot checkout (same order as opbridge/opdir.py).
# $OPENPILOT_DIR wins; then /Volumes/opdev/openpilot (scripts/opdev_mount.sh); then ~/openpilot.
if [ -n "${OPENPILOT_DIR:-}" ]; then
  OP="$OPENPILOT_DIR"
elif [ -d /Volumes/opdev/openpilot/openpilot ] || [ -d "$(dirname "${BASH_SOURCE[0]}")/../third_party/opdev.sparsebundle" ]; then
  OP=/Volumes/opdev/openpilot
else
  OP="$HOME/openpilot"
fi
