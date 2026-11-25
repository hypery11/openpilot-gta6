#!/usr/bin/env bash
# openpilot-gta6 一鍵安裝（Apple Silicon Mac；13 吋 MacBook Pro M1 或 Mac mini 都適用）。
# 可以重複執行。步驟：Homebrew 套件 → Python 環境 → 編譯 rpbridge → 下載／匯出模型 → 跑測試。
set -euo pipefail
cd "$(dirname "$0")/.."
ROOT="$(pwd)"

say() { printf '\n\033[1;32m==> %s\033[0m\n' "$*"; }

if ! command -v brew >/dev/null 2>&1; then
  echo "找不到 Homebrew，請先安裝：https://brew.sh" >&2
  exit 1
fi
if [[ "$(uname -m)" != "arm64" ]]; then
  echo "這個專案只支援 Apple Silicon（arm64）。" >&2
  exit 1
fi

say "安裝 uv 與基本工具"
brew list uv >/dev/null 2>&1 || brew install uv

say "建立 Python 環境（uv sync）"
uv sync

say "編譯 rpbridge（libchiaki；第一次約 5–10 分鐘）"
if [ -d bridge ]; then
  bash scripts/build_bridge.sh
else
  bash scripts/get_rpbridge.sh        # 公開版：rpbridge 在自己的 repo，下載釘選的版本來建
fi

say "下載 openpilot 駕駛模型"
uv run python tools/fetch_openpilot_model.py || echo "（openpilot 模型下載失敗，可稍後重跑 tools/fetch_openpilot_model.py）"

if ls models/yolo/*.mlpackage >/dev/null 2>&1; then
  say "YOLO Core ML 模型已存在，略過匯出"
else
  say "匯出 YOLO Core ML 模型（需要下載 ultralytics＋PyTorch，約 1 GB；也可以從另一台 Mac 複製 models/yolo/）"
  uv run --with ultralytics python tools/export_yolo_coreml.py || echo "（YOLO 匯出失敗：偵測器會停用，其它功能照常）"
fi

say "跑單元測試"
uv run pytest -q || echo "（有測試失敗，請看上面的輸出）"

cat <<EOF

完成。下一步（詳見 README.md）：
  1. 註冊 PS5：scripts/rpbridge.sh register --host <PS5 IP> --psn-account-id <base64> --pin <8 位數>
  2. Remote Play 版：scripts/run_bridge.sh
                     uv run python tools/manual_drive.py      # 先用鍵盤確認控制路徑
                     uv run python -m opgta6.app.drive
  3. 鏡頭版：       scripts/rpbridge.sh run --wake --no-video
                     uv run python -m opgta6.app.drive --source camera
EOF
