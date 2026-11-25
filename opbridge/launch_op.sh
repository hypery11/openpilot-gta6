#!/usr/bin/env bash
# 啟動完整 openpilot（manager）給 GTA6 用：PC 模擬模式、假 Civic 2022、openpilot-gta6 補丁參數。
# 照 openpilot/tools/sim/launch_openpilot.sh；影像由 opbridge/run.py 經 VisionIPC 送進來。
#
# 用法：opbridge/launch_op.sh        （Ctrl-C 結束；profile 見 opbridge/profiles.py，預設 gta-vcam；OPGTA6_PROFILE=gta 是舊的直接送）
# 相機幾何（OPGTA6_PC_FOCAL、OPGTA6_PITCH_DEG、OPGTA6_RADAR_TO_CAMERA、OPGTA6_LEAD_MIN_X）一律由 profile 決定，
# 並寫進 ~/.config/openpilot-gta6/op_profile.json，run.py 會檢查兩邊一致。
# 其他可用環境變數覆寫：OPGTA6_STEER_DELAY、OPGTA6_LONG_DELAY、OPGTA6_E2E_LONG、OPGTA6_YAW_DEG
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
# 一次只能一組 openpilot（兩組會搶同一套 msgq／VisionIPC）
if pgrep -f "openpilot/system/manager/manager.py|openpilot\.(selfdrive|system|common|tools)\." >/dev/null; then
  echo "[launch_op] openpilot is already running: stop it first with opbridge/stop_op.sh" >&2
  exit 1
fi
# shellcheck source=../scripts/opdir.sh
source "$ROOT/scripts/opdir.sh"
if [ "$OP" = /Volumes/opdev/openpilot ]; then "$ROOT/scripts/opdev_mount.sh" >/dev/null; fi
# shellcheck disable=SC1091
source "$OP/.venv/bin/activate"

export PASSIVE="0" NOBOARD="1" SIMULATION="1" SKIP_FW_QUERY="1" FINGERPRINT="HONDA_CIVIC_2022"
export BLOCK="${BLOCK:-},camerad,loggerd,encoderd,micd,logmessaged,manage_athenad,ui"
# 相機幾何由 profile 決定（gta：焦距 1371、俯角 9.3°、鏡頭到車頭 12.25 m、14.25 m 內的正前方「前車」= 自己的車）
PROFILE="${OPGTA6_PROFILE:-gta-vcam}"
for v in OPGTA6_PC_FOCAL OPGTA6_PITCH_DEG OPGTA6_RADAR_TO_CAMERA OPGTA6_LEAD_MIN_X; do
  if [ -n "${!v:-}" ]; then echo "[launch_op] ignoring $v=${!v}: camera geometry comes from profile $PROFILE" >&2; unset "$v"; fi
done
eval "$(cd "$ROOT" && python -m opbridge.profiles env "$PROFILE")"
echo "[launch_op] profile $PROFILE: focal $OPGTA6_PC_FOCAL, pitch $OPGTA6_PITCH_DEG, radar_to_camera $OPGTA6_RADAR_TO_CAMERA, lead_min_x $OPGTA6_LEAD_MIN_X"
# 延遲：lagd 只在 50 mph 以上學、上限 0.65 s → 用不到；發布值 = steerActuatorDelay + 0.2。
# opbridge/fit.py（9 趟閉環）：搖桿 → 鏡頭偏航率的相關性在 1.2 s 最高（含追尾鏡頭跟隨延遲）→ 0.8 + 0.2 = 1.0 s
# （modeld 再加 LAT_SMOOTH 0.1 與影格延遲 → action_t ≈ 1.2 s，模型的 action 頭以它為輸入）
# 每個 profile 自己的值（opbridge/profiles.py steer_delay_s：GTA 0.8、模擬器 0.45）；明確設定 OPGTA6_STEER_DELAY 優先
export OPGTA6_STEER_DELAY="${OPGTA6_STEER_DELAY:-${OPGTA6_STEER_DELAY_PROFILE:-0.8}}"
echo "[launch_op] steer actuator delay ${OPGTA6_STEER_DELAY} s (published lateral delay = +0.2 s)"
export OPGTA6_LONG_DELAY="${OPGTA6_LONG_DELAY:-0.5}"
# e2e 縱向：0 = 不用（MPC＋巡航，預設；夜間模型在追尾視角下行駛中也一直說減速 → 走走停停）；
# 2 = 行駛中照用、靜止時只在明確要停時參與（白天要停紅燈時用）
export OPGTA6_E2E_LONG="${OPGTA6_E2E_LONG:-0}"
# 假前車否決（patches/0007 + opbridge/leadveto.py）：run.py 用 YOLO 確認視覺前車，沒確認的接縫假前車寫進這個檔
export OPGTA6_LEAD_VETO_FILE="${OPGTA6_LEAD_VETO_FILE:-/tmp/opgta6_lead_veto}"

# 駕駛模型：small = 釘住版 openpilot 內建（34M）；big = comma 的 chestnut 級模型（382M，同版 tinygrad 編成 Metal，
# Mac 上每張約 32 ms）。輸入輸出格式相同，modeld 從 pkl 的 metadata 讀輸出切片，所以只換檔案（APFS clone，瞬間完成）。
# 模型檔：$MD/driving_tinygrad.{small,big}.pkl（big 的來源與編法見 reports/開源自動駕駛模型評估.md 第 2 節）
export OPGTA6_MODEL="${OPGTA6_MODEL:-small}"
MD="$OP/openpilot/selfdrive/modeld/models"
case "$OPGTA6_MODEL" in small|big) ;; *) echo "[launch_op] OPGTA6_MODEL must be small or big" >&2; exit 1 ;; esac
[ -f "$MD/driving_tinygrad.small.pkl" ] || cp -c "$MD/driving_tinygrad.pkl" "$MD/driving_tinygrad.small.pkl"
[ -f "$MD/driving_tinygrad.$OPGTA6_MODEL.pkl" ] || { echo "[launch_op] missing $MD/driving_tinygrad.$OPGTA6_MODEL.pkl" >&2; exit 1; }
cp -c "$MD/driving_tinygrad.$OPGTA6_MODEL.pkl" "$MD/driving_tinygrad.pkl"
echo "[launch_op] driving model: $OPGTA6_MODEL ($(du -h "$MD/driving_tinygrad.pkl" | cut -f1))"

cd "$OP"
python "$ROOT/opbridge/params.py" --pitch-deg "$OPGTA6_PITCH_DEG" --yaw-deg "${OPGTA6_YAW_DEG:-0}"
# 我們的 patch 改到執行期程式碼：先用真的訊息跑一次，炸了就不啟動（manager 不會重啟當掉的 plannerd）
SIMULATION=1 python "$ROOT/opbridge/op_smoke.py" || exit 1
(cd "$ROOT" && python -m opbridge.profiles write-state "$PROFILE" $$)  # exec 之後 manager 沿用這個 PID
cd "$OP/openpilot/system/manager"
exec ./manager.py
