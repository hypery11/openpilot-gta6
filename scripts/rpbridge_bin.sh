#!/usr/bin/env bash
# Locate the rpbridge binary (sourced by other scripts): $RPBRIDGE → bridge/build/rpbridge (source in the same folder)
# → third_party/rpbridge/build/rpbridge (downloaded and built by scripts/get_rpbridge.sh). Not found → RPBRIDGE_BIN is empty.
_opgta6_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
RPBRIDGE_BIN=""
for _c in "${RPBRIDGE:-}" "$_opgta6_root/bridge/build/rpbridge" "$_opgta6_root/third_party/rpbridge/build/rpbridge"; do
	if [ -n "$_c" ] && [ -x "$_c" ]; then
		RPBRIDGE_BIN="$_c"
		break
	fi
done
if [ -d "$_opgta6_root/bridge" ]; then
	RPBRIDGE_BUILD="bash scripts/build_bridge.sh"
else
	RPBRIDGE_BUILD="bash scripts/get_rpbridge.sh"
fi
unset _c _opgta6_root
