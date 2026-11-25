"""把 GTA 的追尾鏡頭轉回車後：以小地圖路線的方向當回饋，用右搖桿小幅轉動，直到路線朝正上方。

  uv run python tools/align_camera.py
  uv run python tools/align_camera.py --minimap configs/minimap_gta6.json --tol 8

前提：車子大致順著導航路線停著（路線方向 ≈ 車頭方向）、小地圖看得到路線。
停車後 GTA 的追尾鏡頭不會自己轉回車後，而小地圖是跟著鏡頭轉的；鏡頭在側面時直接啟用，
控制器會以為路線在旁邊而猛打方向盤。開車前先跑這支（drive.py 也會在鏡頭沒對正時拒絕啟用）。
只動右搖桿、不按任何按鈕；接在 Mac 上的手把一動就中止。
"""

from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from opgta6.ipc.shm import FrameRingReader  # noqa: E402
from opgta6.ipc.udp import CommandSender, TelemetryReceiver  # noqa: E402
from opgta6.protocol import CMD_AUTOPILOT, SHM_DEFAULT_NAME, Pad, stick_from_float  # noqa: E402
from opgta6.vision.minimap import MinimapConfig, MinimapRoute  # noqa: E402


def route_angle_deg(bgr: np.ndarray, cfg: MinimapConfig) -> float | None:
    """路線（離箭頭最近的那塊顏色區域）由近到遠的方向，相對螢幕正上方、順時針為正（度）。"""
    h, w = bgr.shape[:2]
    x0, y0, x1, y1 = (int(round(cfg.roi[0] * w)), int(round(cfg.roi[1] * h)),
                      int(round(cfg.roi[2] * w)), int(round(cfg.roi[3] * h)))
    roi = bgr[y0:y1, x0:x1]
    mask = MinimapRoute.hsv_mask(cv2.cvtColor(roi, cv2.COLOR_BGR2HSV), cfg.hsv_ranges)
    n, lab, st, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    ax, ay = cfg.arrow_xy[0] * (x1 - x0), cfg.arrow_xy[1] * (y1 - y0)
    best, bd = None, 1e9
    for k in range(1, n):
        if st[k][4] < 50:
            continue
        ys, xs = np.nonzero(lab == k)
        d = float(np.min(np.hypot(xs - ax, ys - ay)))
        if d < bd:
            best, bd = (xs, ys), d
    if best is None or bd > 0.35 * (y1 - y0):
        return None
    xs, ys = best
    dist = np.hypot(xs - ax, ys - ay)
    if dist.max() - dist.min() < 15:
        return None
    near = dist <= np.percentile(dist, 15)
    far = dist >= np.percentile(dist, 85)
    dx = xs[far].mean() - xs[near].mean()
    dy = ys[far].mean() - ys[near].mean()
    return math.degrees(math.atan2(dx, -dy))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--shm", default=SHM_DEFAULT_NAME)
    ap.add_argument("--minimap", default="configs/minimap_gta6.json")
    ap.add_argument("--tol", type=float, default=8.0, help="路線方向容許誤差（度）")
    ap.add_argument("--timeout", type=float, default=20.0)
    ap.add_argument("--gain", type=float, default=0.004, help="每度誤差的搖桿量（脈衝 120 ms）")
    args = ap.parse_args()

    cfg = MinimapConfig.load(Path(__file__).resolve().parents[1] / args.minimap)
    rd = FrameRingReader(args.shm)
    if not rd.open(wait_s=3.0):
        sys.exit("沒有影格：rpbridge 有在跑嗎？")
    tx = CommandSender(claim="align_camera")
    tr = TelemetryReceiver(takeover=True).start()

    def hold(pad: Pad, sec: float) -> bool:
        t_end = time.monotonic() + sec
        while time.monotonic() < t_end:
            tel, _ = tr.latest()
            if tel is not None and tel.override:
                return False
            tx.send(pad, CMD_AUTOPILOT)
            time.sleep(1 / 60)
        return True

    def measure(n: int = 3) -> float | None:
        vals = []
        t_end = time.monotonic() + 1.0
        while len(vals) < n and time.monotonic() < t_end:
            f = rd.wait(0.1)
            if f is None:
                continue
            a = route_angle_deg(f.bgr(), cfg)
            if a is not None:
                vals.append(a)
        return float(np.median(vals)) if vals else None

    # 先送一點左搖桿把閒置的電影視角叫回來（停著時前輪左右擺一下）
    hold(Pad(lx=stick_from_float(0.35)), 0.1)
    hold(Pad(lx=stick_from_float(-0.35)), 0.1)
    hold(Pad(), 0.6)
    sign = 1.0  # 右搖桿往右 → 鏡頭往右看 → 小地圖逆時針轉 → 路線角度變小（第一次脈衝後會驗證）
    good = 0
    t0 = time.monotonic()
    prev = measure()
    print(f"路線方向 {prev if prev is None else round(prev, 1)}°")
    while time.monotonic() - t0 < args.timeout:
        if prev is None:
            print("看不到小地圖路線（HUD 被藏起來？）→ 再叫一次鏡頭")
            hold(Pad(lx=stick_from_float(0.35)), 0.1)
            hold(Pad(), 0.5)
            prev = measure()
            continue
        if abs(prev) <= args.tol:
            good += 1
            if good >= 2:
                print(f"對正：路線方向 {prev:+.1f}°")
                break
            hold(Pad(), 0.3)
            prev = measure()
            continue
        good = 0
        amt = float(np.clip(args.gain * abs(prev) + 0.25, 0.25, 0.8)) * (1 if prev > 0 else -1) * sign
        if not hold(Pad(rx=stick_from_float(amt)), 0.12):
            print("人類接管 → 中止")
            break
        hold(Pad(), 0.35)  # 等鏡頭反應（迴路延遲約 0.2 s）
        cur = measure()
        if cur is not None:
            print(f"右搖桿 {amt:+.2f} → 路線方向 {prev:+.1f}° → {cur:+.1f}°")
            # 第一次發現方向相反（誤差變大且同號）就翻轉
            if abs(cur) > abs(prev) + 2 and np.sign(cur) == np.sign(prev):
                sign = -sign
                print("方向相反，翻轉")
        prev = cur
    else:
        print("逾時：沒有對正")
    tr.stop()
    rd.close()


if __name__ == "__main__":
    main()
