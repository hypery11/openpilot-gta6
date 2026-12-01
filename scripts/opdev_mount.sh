#!/usr/bin/env bash
# Mount the openpilot development disk image at /Volumes/opdev (the path cannot contain spaces: openpilot's build and run scripts do not handle them).
# The image itself is on the external drive at third_party/opdev.sparsebundle (APFS sparse bundle, max 80 GB, grows as used).
# Usage: scripts/opdev_mount.sh        # mount (skipped if already mounted)
#        hdiutil detach /Volumes/opdev  # unmount
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
IMG="$ROOT/third_party/opdev.sparsebundle"
if [ -d /Volumes/opdev/openpilot ]; then
	echo "/Volumes/opdev is already mounted"
	exit 0
fi
[ -d "$IMG" ] || { echo "not found: $IMG" >&2; exit 1; }
hdiutil attach "$IMG" >/dev/null
echo "mounted /Volumes/opdev (openpilot is at /Volumes/opdev/openpilot)"
