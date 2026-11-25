"""用 Mac 鍵盤透過 bridge 開車：驗證「Python → rpbridge → Remote Play → PS5」這條控制路徑。

  uv run python tools/manual_drive.py            # 接 rpbridge（或 opgta6.sim）
按鍵（在影像視窗裡）：
  A / D   方向盤往左 / 右推一格（放開會慢慢回正）
  W / S   油門 / 煞車（每按一下 +0.15，會慢慢放開）
  空白鍵  全部歸零
  Q / Esc 離開（離開時送中立值）
指令帶 CMD_AUTOPILOT 旗標，所以會被 bridge 當成自動駕駛輸出；實體手把一動就會被人類接管。
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2  # noqa: E402

from opgta6.control.mixer import make_pad  # noqa: E402
from opgta6.ipc.udp import CommandSender, TelemetryReceiver  # noqa: E402
from opgta6.protocol import CMD_AUTOPILOT, CMD_PORT, SHM_DEFAULT_NAME, TELEM_PORT, Pad  # noqa: E402
from opgta6.sources.remoteplay import ShmSource  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--shm", default=SHM_DEFAULT_NAME)
    ap.add_argument("--cmd-port", type=int, default=CMD_PORT)
    ap.add_argument("--telem-port", type=int, default=TELEM_PORT)
    ap.add_argument("--scale", type=float, default=0.6, help="視窗縮放")
    ap.add_argument("--max-throttle", type=float, default=0.6)
    args = ap.parse_args()

    src = ShmSource(args.shm)
    src.start()
    tx = CommandSender(port=args.cmd_port, claim="manual_drive")
    rx = TelemetryReceiver(port=args.telem_port, takeover=True).start()
    steer = throttle = brake = 0.0
    last = time.monotonic()
    img = None
    lat_ms = 0.0
    print(__doc__)
    try:
        while True:
            f = src.read(timeout_s=1 / 60)
            now = time.monotonic()
            dt, last = now - last, now
            if f is not None:
                img = f.bgr()
                lat_ms = (time.monotonic_ns() - f.t_capture_ns) / 1e6
            # 自動回正／放開
            steer -= min(abs(steer), 1.2 * dt) * (1 if steer > 0 else -1)
            throttle = max(0.0, throttle - 0.3 * dt)
            brake = max(0.0, brake - 0.6 * dt)
            key = cv2.waitKey(1) & 0xFF if img is not None else -1
            if key in (ord("q"), 27):
                break
            if key == ord("a"):
                steer = max(-1.0, steer - 0.15)
            elif key == ord("d"):
                steer = min(1.0, steer + 0.15)
            elif key == ord("w"):
                throttle, brake = min(args.max_throttle, throttle + 0.15), 0.0
            elif key == ord("s"):
                brake, throttle = min(1.0, brake + 0.25), 0.0
            elif key == ord(" "):
                steer = throttle = brake = 0.0
            tx.send(make_pad(steer, throttle, brake), CMD_AUTOPILOT)
            if img is not None:
                view = cv2.resize(img, None, fx=args.scale, fy=args.scale)
                t, _ = rx.latest()
                s1 = f"steer {steer:+.2f}  R2 {throttle:.2f}  L2 {brake:.2f}   frame age {lat_ms:.0f} ms"
                if t is None:
                    s2 = "沒有 bridge 遙測".encode("ascii", "replace").decode() + " (no telemetry)"
                else:
                    s2 = (f"session={'ok' if t.session else 'down'} override={t.override} "
                          f"out lx={t.output.lx} r2={t.output.r2} l2={t.output.l2} fps={t.decode_fps:.1f}")
                for i, s in enumerate((s1, s2)):
                    cv2.putText(view, s, (12, 28 + 26 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 4, cv2.LINE_AA)
                    cv2.putText(view, s, (12, 28 + 26 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
                cv2.imshow("openpilot-gta6 manual drive", view)
    finally:
        for _ in range(5):
            tx.send(Pad(), 0)
            time.sleep(0.01)
        rx.stop()
        src.stop()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
