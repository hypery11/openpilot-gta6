"""Remote Play live view (view only: sends no commands, receives no telemetry).

  uv run python tools/rp_view.py                 # window on the Mac + web page at http://<mac IP>:8080
  uv run python tools/rp_view.py --no-window     # web page only (watch from a phone, tablet or another computer)

Window keys: q / Esc close, f toggle full screen.
Only reads shared memory, so it can run alongside latency_test, sysid and similar tools;
close it before running drive.py (which has its own web page), or pick another port with --web-port.
"""

from __future__ import annotations

import argparse
import socket
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from opgta6.app.ui import MjpegServer  # noqa: E402
from opgta6.protocol import SHM_DEFAULT_NAME  # noqa: E402
from opgta6.sources.remoteplay import ShmSource  # noqa: E402
from opbridge import hud as op_hud  # noqa: E402

WIN = "openpilot-gta6 - PS5 Remote Play"


def lan_ip() -> str:
    """LAN IP (for phones to connect). Proxy/VPN TUN interfaces (198.18.x.x etc.) take over the default route, so check the physical interfaces first."""
    import ipaddress
    import subprocess

    for i in range(10):
        try:
            out = subprocess.run(["ipconfig", "getifaddr", f"en{i}"], capture_output=True, text=True, timeout=1)
        except (OSError, subprocess.SubprocessError):
            break
        ip = out.stdout.strip()
        if ip:
            try:
                if ipaddress.ip_address(ip).is_private and not ip.startswith("198.18."):
                    return ip
            except ValueError:
                pass
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect(("10.255.255.255", 1))  # sends no packet; just makes the system pick the outbound interface
        return s.getsockname()[0]
    except OSError:
        return "127.0.0.1"
    finally:
        s.close()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--shm", default=SHM_DEFAULT_NAME)
    ap.add_argument("--web-port", type=int, default=8080)
    ap.add_argument("--web-fps", type=float, default=30.0)
    ap.add_argument("--width", type=int, default=1280, help="display width (web page and window)")
    ap.add_argument("--no-window", action="store_true")
    args = ap.parse_args()

    src = ShmSource(args.shm)
    src.start()
    try:
        hud_rx = op_hud.HudReceiver()  # while opbridge/run.py is running: draw openpilot's view and state on top
        view_rx = op_hud.ViewReceiver()  # and the image openpilot actually sees (bottom right, semi-transparent)
        adv_rx = op_hud.HudReceiver(op_hud.ADVICE_PORT, stale_s=1e9)  # advice from an external advisor (top banner; optional)
    except OSError as e:
        hud_rx = view_rx = adv_rx = None
        print(f"openpilot HUD off ({e})", flush=True)
    web = MjpegServer(args.web_port, fps=args.web_fps).start()
    print(f"web page: http://{lan_ip()}:{args.web_port} (this Mac: http://localhost:{args.web_port})", flush=True)
    if not args.no_window:
        cv2.namedWindow(WIN, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(WIN, args.width, args.width * 9 // 16)
    full = False
    n, t_win, fps = 0, time.monotonic(), 0.0
    last_img = None
    last_ok = 0.0
    try:
        while True:
            f = src.read(timeout_s=0.05)
            now = time.monotonic()
            if f is not None:
                img = f.bgr()
                h, w = img.shape[:2]
                if w != args.width:
                    img = cv2.resize(img, (args.width, args.width * h // w), interpolation=cv2.INTER_AREA)
                n += 1
                if now - t_win >= 1.0:
                    fps, n, t_win = n / (now - t_win), 0, now
                age_ms = (time.monotonic_ns() - f.t_capture_ns) / 1e6
                pkt = hud_rx.latest() if hud_rx is not None else None
                if pkt is not None:
                    try:
                        op_hud.draw(img, pkt)
                    except Exception as e:  # noqa: BLE001
                        cv2.putText(img, f"HUD error: {e}"[:60], (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
                adv = adv_rx.latest() if adv_rx is not None else None
                if adv is not None:
                    op_hud.draw_advice(img, adv, time.monotonic() - adv_rx._t)
                view = view_rx.latest() if view_rx is not None else None
                if view is not None:
                    op_hud.draw_view(img, view)
                web.publish(img, {"fps": round(fps, 1), "width": f.width, "height": f.height, "age_ms": round(age_ms, 1)})
                last_img, last_ok = img, now
            elif now - last_ok > 1.0:
                # no frames: show a waiting screen (bridge not running, PS5 in standby or stream interrupted)
                img = np.zeros((args.width * 9 // 16, args.width, 3), np.uint8)
                if last_img is not None:
                    img = (last_img * 0.3).astype(np.uint8)
                cv2.putText(img, "waiting for rpbridge / PS5 stream...", (40, 80), cv2.FONT_HERSHEY_SIMPLEX, 1.1,
                            (255, 255, 255), 2, cv2.LINE_AA)
                web.publish(img, {"fps": 0, "waiting": True})
                last_img = None if last_img is None else last_img
                if args.no_window:
                    time.sleep(0.2)
            else:
                img = None
            if not args.no_window:
                if img is not None:
                    cv2.imshow(WIN, img)
                k = cv2.waitKey(1) & 0xFF
                if k in (ord("q"), 27):
                    break
                if k == ord("f"):
                    full = not full
                    cv2.setWindowProperty(WIN, cv2.WND_PROP_FULLSCREEN,
                                          cv2.WINDOW_FULLSCREEN if full else cv2.WINDOW_NORMAL)
                if cv2.getWindowProperty(WIN, cv2.WND_PROP_VISIBLE) < 1:
                    break
    except KeyboardInterrupt:
        pass
    finally:
        web.stop()
        src.stop()
        if not args.no_window:
            cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
