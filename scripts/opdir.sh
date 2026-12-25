# shellcheck shell=bash
# Sourced by the launch scripts: sets OP to the patched openpilot checkout (same order as opbridge/opdir.py).
# $OPENPILOT_DIR wins; then the path in ~/.config/openpilot-gta6/openpilot_dir (optional); then /Volumes/opdev/openpilot (scripts/opdev_mount.sh); then ~/openpilot.
_chosen="$(head -n 1 "$HOME/.config/openpilot-gta6/openpilot_dir" 2>/dev/null || true)"
case "$_chosen" in "~/"*) _chosen="$HOME/${_chosen#"~/"}" ;; esac
# a checkout on the disk image counts even when the image is not mounted yet (the launch scripts mount it)
case "$_chosen" in "") ;; /Volumes/opdev/*) [ -d /Volumes/opdev ] && [ ! -d "$_chosen/openpilot" ] && _chosen="" ;; *) [ -d "$_chosen/openpilot" ] || _chosen="" ;; esac
if [ -n "${OPENPILOT_DIR:-}" ]; then
  OP="$OPENPILOT_DIR"
elif [ -n "$_chosen" ]; then
  OP="$_chosen"
elif [ -d /Volumes/opdev/openpilot/openpilot ] || [ -d "$(dirname "${BASH_SOURCE[0]}")/../third_party/opdev.sparsebundle" ]; then
  OP=/Volumes/opdev/openpilot
else
  OP="$HOME/openpilot"
fi
