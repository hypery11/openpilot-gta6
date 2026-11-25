#!/usr/bin/env bash
# 掛載 openpilot 開發用的磁碟映像檔到 /Volumes/opdev（路徑不能有空格：openpilot 的建置與執行腳本不處理空格）。
# 映像檔本體在外接硬碟 third_party/opdev.sparsebundle（APFS sparse bundle，最大 80 GB，用多少佔多少）。
# 用法：scripts/opdev_mount.sh        # 掛上（已掛就略過）
#       hdiutil detach /Volumes/opdev  # 卸載
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
IMG="$ROOT/third_party/opdev.sparsebundle"
if [ -d /Volumes/opdev/openpilot ]; then
	echo "/Volumes/opdev 已掛載"
	exit 0
fi
[ -d "$IMG" ] || { echo "找不到 $IMG" >&2; exit 1; }
hdiutil attach "$IMG" >/dev/null
echo "已掛載 /Volumes/opdev（openpilot 在 /Volumes/opdev/openpilot）"
