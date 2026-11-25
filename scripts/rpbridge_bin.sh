#!/usr/bin/env bash
# rpbridge 執行檔在哪（給其他腳本 source）：$RPBRIDGE → bridge/build/rpbridge（同一個資料夾裡的原始碼）
# → third_party/rpbridge/build/rpbridge（scripts/get_rpbridge.sh 下載建置的）。找不到 → RPBRIDGE_BIN 為空。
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
