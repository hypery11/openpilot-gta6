#!/usr/bin/env bash
# Run rpbridge without remembering where it is installed: scripts/rpbridge.sh discover | register … | run --wake | selftest
set -euo pipefail
# shellcheck source=rpbridge_bin.sh
source "$(dirname "${BASH_SOURCE[0]}")/rpbridge_bin.sh"
if [ -z "$RPBRIDGE_BIN" ]; then
	echo "rpbridge is not built yet: run $RPBRIDGE_BUILD (or set RPBRIDGE=/path/to/rpbridge)" >&2
	exit 1
fi
exec "$RPBRIDGE_BIN" "$@"
