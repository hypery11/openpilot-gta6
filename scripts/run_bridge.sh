#!/usr/bin/env bash
# 持續執行 rpbridge：串流斷線（PS5 結束遙控遊玩、暫時被佔用、進入休眠…）就自動重連；
# --wake 會先把待機中的 PS5 叫醒。bridge 內建保持喚醒（--keepalive-s，預設 180 s 沒輸入就輕推左搖桿）。
#
# 用法：scripts/run_bridge.sh [rpbridge run 的額外參數…]
#   OPGTA6_ALLOW_BUTTONS=0x48ff  自動駕駛可用的按鈕（預設：△ × ○ □ 十字鍵 R3 觸控板；不含 Options／PS）
# 停止：Ctrl-C，或 kill 這支腳本的 PID（會先請 rpbridge 正常結束、送出中立狀態）
set -u
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
# shellcheck source=rpbridge_bin.sh
source "$ROOT/scripts/rpbridge_bin.sh"
BIN="$RPBRIDGE_BIN"
if [ -z "$BIN" ]; then
	echo "[run_bridge] rpbridge is not built yet: run $RPBRIDGE_BUILD (or set RPBRIDGE=/path/to/rpbridge)" >&2
	exit 1
fi
BUTTONS="${OPGTA6_ALLOW_BUTTONS:-0x48ff}"
child=""
stop() {
	[ -n "$child" ] && kill -INT "$child" 2>/dev/null && wait "$child" 2>/dev/null
	exit 0
}
trap stop INT TERM
# 退避：需要登入密碼（exit 4）要等使用者在主機登入或寫 login_pin → 固定每 60 s 試一次
# （每次只是一個 session request，不會送密碼；之前每 3 s 一次太密，最多 600 s 又讓使用者登入後要等太久）；
# 其他錯誤若連線撐不到 30 s 就加倍等待（3 → 6 → … → 60 s），正常串流過一段時間再斷就回到 3 s。
delay=3
pin_delay=60
while true; do
	t0=$(date +%s)
	"$BIN" run --wake --allow-buttons "$BUTTONS" "$@" &
	child=$!
	wait "$child"
	code=$?
	child=""
	lived=$(( $(date +%s) - t0 ))
	if [ "$code" -eq 4 ]; then
		wait_s=$pin_delay
		echo "[run_bridge] $(date '+%H:%M:%S') PS5 wants the console login passcode (not configured): retrying in ${wait_s} s" >&2
	else
		pin_delay=60
		if [ "$lived" -lt 30 ]; then
			wait_s=$delay
			delay=$(( delay * 2 > 60 ? 60 : delay * 2 ))
		else
			delay=3
			wait_s=3
		fi
		echo "[run_bridge] $(date '+%H:%M:%S') rpbridge exited ($code) after ${lived} s; reconnecting in ${wait_s} s" >&2
	fi
	sleep "$wait_s" &
	child=$!
	wait "$child"
	child=""
done
