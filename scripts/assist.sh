#!/usr/bin/env bash
# 「輔助駕駛模式（assist）」：openpilot＋轉接層在背景待命，實體手把（接在 Mac 上的 DualSense）按兩下 Create 鍵開啟自動駕駛。
#
#   scripts/assist.sh                    # 預設巡航 50 km/h（沒標線的路 25 km/h）
#   scripts/assist.sh --cruise-kph 50    # 其他參數直接給 opbridge/run.py
#
# 開啟：Create 鍵按兩下（0.6 s 內）。關閉：再按兩下，或踩煞車、打方向（超過 0.25 s）→ 立刻交還給你。
# 只踩油門不會關閉：rpbridge 把油門疊加上去（加速，方向盤仍由 openpilot 控制；openpilot 也是這樣）。
# 開著時：openpilot 車道維持、車子自己的 AEB、照遊戲 GPS 指示轉彎／換車道、卡住時按住 R3 倒車脫困；
# 沒有標線的路照樣跟著模型的路徑開，限速 25 km/h（--unmarked-kph）。
# 需要：rpbridge 在跑（scripts/run_bridge.sh；Create 鍵預設被攔截、不會傳給 PS5）、openpilot 用 gta-vcam 在跑
#      （opbridge/launch_op.sh；這支腳本會檢查）。畫面與 HUD：tools/rp_view.py（http://<mac>:8080）。
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
STATE="${OPGTA6_CONFIG_DIR:-$HOME/.config/openpilot-gta6}/op_profile.json"
if ! pgrep -f "openpilot/system/manager/manager.py" >/dev/null; then
  echo "[assist] openpilot is not running: start it first, e.g. OPGTA6_MODEL=big OPGTA6_E2E_LONG=3 opbridge/launch_op.sh" >&2
  exit 1
fi
profile=$(python3 -c "import json,sys; print(json.load(open(sys.argv[1]))['profile'])" "$STATE" 2>/dev/null || echo "?")
if [ "$profile" != "gta-vcam" ]; then
  echo "[assist] openpilot runs profile '$profile', expected gta-vcam (opbridge/stop_op.sh, then OPGTA6_E2E_LONG=3 opbridge/launch_op.sh)" >&2
  exit 1
fi
# 50 km/h：2026-11-20 實測 180 s，接合 98%、車道置中誤差中位 0.32 m（p90 0.6 m）、方向盤平順。
# 70 km/h 在市區會闖紅燈（openpilot 減速後又被巡航拉回去），紅燈處理做好前先不要再高
exec "$ROOT/opbridge/run.sh" --live --drive --arm gesture --engage-gate off --engage-delay-s 1.0 \
  --cruise-kph 50 --throttle-max 0.75 --duration-s 0 "$@"
