#!/usr/bin/env bash
# Fetch and build rpbridge, the Remote Play client this project drives the console through.
# It lives in its own repository: https://github.com/hypery11/rpbridge
#
#   scripts/get_rpbridge.sh             # clone the pinned tag into third_party/rpbridge and build it
#   scripts/get_rpbridge.sh --clean     # extra arguments go to rpbridge's scripts/build.sh
#
# Already have rpbridge somewhere else? Skip this and set RPBRIDGE=/path/to/build/rpbridge.
# To try a branch or a fork: RPBRIDGE_REPO=https://github.com/you/rpbridge.git RPBRIDGE_REF=my-branch
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
REPO="${RPBRIDGE_REPO:-https://github.com/hypery11/rpbridge.git}"
REF="${RPBRIDGE_REF:-v0.1.0}"
DIR="$ROOT/third_party/rpbridge"

if [ -d "$DIR/.git" ]; then
	have="$(git -C "$DIR" describe --tags --always 2>/dev/null || echo unknown)"
	if [ "$have" != "$REF" ]; then
		echo "[get_rpbridge] updating $DIR from $have to $REF"
		git -C "$DIR" fetch --depth 1 origin "$REF"
		git -C "$DIR" checkout -q FETCH_HEAD
	fi
else
	echo "[get_rpbridge] cloning $REPO ($REF) into third_party/rpbridge"
	mkdir -p "$ROOT/third_party"
	git clone --depth 1 --branch "$REF" "$REPO" "$DIR"
fi
bash "$DIR/scripts/build.sh" "$@"
# The driving stack and rpbridge must speak the same protocol version.
want="$(sed -n 's/^PROTOCOL_VERSION = \([0-9]*\).*/\1/p' "$ROOT/opgta6/protocol.py")"
got="$(sed -n 's/^#define RPB_PROTOCOL_VERSION \([0-9]*\).*/\1/p' "$DIR/include/rpb_protocol.h")"
if [ "$want" != "$got" ]; then
	echo "[get_rpbridge] protocol mismatch: this repository speaks version $want, rpbridge $REF speaks $got" >&2
	exit 1
fi
echo "[get_rpbridge] ready: $DIR/build/rpbridge (protocol version $got)"
