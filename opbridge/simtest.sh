#!/usr/bin/env bash
# 模擬器閉環回歸測試：openpilot（profile）＋模擬器 → opbridge 開 N 秒 → 用真值評分（opbridge/simeval.py）→ 全部關掉
#
#   opbridge/simtest.sh simgta-vcam                      # 預設 e2e 0、120 s、NPC 6、巡航 50
#   opbridge/simtest.sh simgta-vcam --e2e 3 --duration 150 -- --ego-boxes gta
#   （-- 之後的參數直接給 opbridge/run.sh）
# 已經有 openpilot 或模擬器在跑就拒絕（一次只能一組）。結果：logs/opbridge_*（run.jsonl + gt.jsonl）。
set -euo pipefail
set -m  # 背景工作各自一個 process group → 收尾時整組關掉（manager 的子程序不會留下來）
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PROFILE="${1:?usage: opbridge/simtest.sh <sim profile> [--e2e N] [--duration S] [--npc N] [--seed N] [--cruise KPH] [-- run.py args]}"
shift
E2E=0 DUR=120 NPC=6 SEED=0 CRUISE=50 SIM_EXTRA=""
while [ $# -gt 0 ]; do
  case "$1" in
    --e2e) E2E="$2"; shift 2 ;;
    --duration) DUR="$2"; shift 2 ;;
    --npc) NPC="$2"; shift 2 ;;
    --seed) SEED="$2"; shift 2 ;;
    --cruise) CRUISE="$2"; shift 2 ;;
    --sim-args) SIM_EXTRA="$2"; shift 2 ;;  # 額外給模擬器（例：--camera chase:h=3.1,back=9.6,pitch=10.3 測幾何誤差）
    --) shift; break ;;
    *) echo "unknown option $1" >&2; exit 2 ;;
  esac
done
if pgrep -f "openpilot/system/manager/manager.py|openpilot\.(selfdrive|system|common|tools)\." >/dev/null; then
  echo "[simtest] openpilot is already running: stop it first (opbridge/stop_op.sh)" >&2; exit 1
fi
if pgrep -f "opgta6.sim" >/dev/null; then
  echo "[simtest] a simulator is already running: stop it first" >&2; exit 1
fi
OUT="$(mktemp -d "${TMPDIR:-/tmp}/simtest.XXXXXX")"
OPGTA6_E2E_LONG="$E2E" OPGTA6_PROFILE="$PROFILE" "$ROOT/opbridge/launch_op.sh" > "$OUT/op.log" 2>&1 &
OP_PID=$!
# shellcheck disable=SC2086
"$ROOT/opbridge/sim.sh" "$PROFILE" --npc "$NPC" --seed "$SEED" --duration $((DUR + 300)) --quiet $SIM_EXTRA > "$OUT/sim.log" 2>&1 &
SIM_PID=$!
cleanup() {
  kill -TERM -- "-$OP_PID" "-$SIM_PID" 2>/dev/null || true
  wait 2>/dev/null || true
  "$ROOT/opbridge/stop_op.sh" >/dev/null || true  # manager 的子程序在另一個 process group
}
trap cleanup EXIT
for _ in $(seq 1 180); do
  grep -q "openpilot longitudinal on" "$OUT/op.log" 2>/dev/null && break
  sleep 0.5
done
grep -q "openpilot longitudinal on" "$OUT/op.log" || { echo "[simtest] openpilot did not start (see $OUT/op.log)" >&2; exit 1; }
sleep 3
echo "[simtest] profile $PROFILE, e2e $E2E, ${DUR} s, cruise $CRUISE, sim extra '$SIM_EXTRA', run.py $* (logs $OUT)"
"$ROOT/opbridge/run.sh" --live --drive --cruise-kph "$CRUISE" --throttle-max 0.8 --engage-gate off --engage-delay-s 1.0 \
  --duration-s "$DUR" "$@" > "$OUT/run.log" 2>&1 || echo "[simtest] run.py exited non-zero (see $OUT/run.log)" >&2
D="$(ls -td "$ROOT"/logs/opbridge_* | head -1)"
echo "[simtest] $D"
python3 "$ROOT/opbridge/simeval.py" "$D"
