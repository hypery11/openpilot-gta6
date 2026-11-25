#!/usr/bin/env python3
"""鏡頭預覽：左邊是原始鏡頭畫面（標記、畫面四邊形、格線），右邊是校正後的螢幕畫面。

用法（在專案根目錄）：
    uv run python tools/camera_preview.py                                # 鏡頭 0，讀寫 configs/screen_calib.json
    uv run python tools/camera_preview.py --device FaceTime --marker-mm 60 --layout side
    uv run python tools/camera_preview.py --intrinsics configs/camera_intrinsics.json
    uv run python tools/camera_preview.py --video rec.mov --loop         # 沒有鏡頭時用錄影
    uv run python tools/camera_preview.py --headless --seconds 15 --save-on-exit   # SSH／不開視窗：鎖定後存檔
    uv run python tools/camera_preview.py --list                         # 列出鏡頭

按鍵：
    l 立刻鎖定        u 解除鎖定（重新搜尋）     s 存校正檔       r 重讀校正檔
    m 手動 4 點校正：依序點畫面的 TL、TR、BR、BL 四角（右鍵或 Backspace 退一步，Esc 取消）；
      看得到標記時會順便算出每個標記的精確偏移，存檔後之後只靠標記就能重建
    p 亮度正規化開／關  n 用目前畫面當亮度參考    b 抗摩爾紋模糊開／關  g 格線  o 小地圖 ROI 疊圖
    w 存快照到 logs/camera_preview/       空白鍵 暫停      h 說明          q／Esc 離開

HUD：cam = 鏡頭實際幀率；loop = 預覽迴圈幀率；age = 從 grab 到顯示的時間（不含電視與鏡頭本身的延遲）；
proc = ScreenRectifier 處理時間。
"""

from __future__ import annotations

import argparse
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from opgta6.sources.camera import CameraError, CameraSource, list_cameras  # noqa: E402
from opgta6.sources.video import VideoFileSource  # noqa: E402
from opgta6.vision.rectify import (  # noqa: E402
    ROLE_NAMES,
    LensIntrinsics,
    RectifierConfig,
    RectifyResult,
    ScreenRectifier,
)

WINDOW = "opgta6 camera_preview"
HUD_H = 64
MINIMAP_ROI = (0.015, 0.73, 0.175, 0.97)  # docs/ARCHITECTURE.md：模擬器小地圖的正規化範圍
HELP = [
    "l lock   u unlock   s save   r reload",
    "m manual 4-click (TL TR BR BL; right-click/Backspace undo; Esc cancel)",
    "p photometric   n set photometric reference   b anti-moire blur",
    "g grid   o minimap ROI overlay   w snapshot   space pause   q quit",
]


def parse_size(s: str) -> tuple[int, int]:
    try:
        w, h = (int(v) for v in s.lower().split("x"))
    except ValueError as e:
        raise argparse.ArgumentTypeError("格式是 WxH，例如 1280x720") from e
    return w, h


def build_rectifier(args: argparse.Namespace) -> ScreenRectifier:
    overrides: dict[str, Any] = {}
    if args.marker_mm is not None:
        overrides["marker_size_mm"] = args.marker_mm
    if args.layout is not None:
        overrides["layout"] = args.layout
    if args.offset_mm is not None:
        overrides["offset_mm"] = tuple(args.offset_mm)
    if args.ids is not None:
        overrides["marker_ids"] = tuple(args.ids)
    if args.out_size is not None:
        overrides["out_size"] = args.out_size
    if args.lock_frames is not None:
        overrides["lock_frames"] = args.lock_frames
    if args.motion_px is not None:
        overrides["motion_px"] = args.motion_px
    if args.blur is not None:
        overrides["blur_sigma"] = args.blur
    if args.photometric is not None:
        overrides["photometric"] = args.photometric
    if args.no_auto_relock:
        overrides["auto_relock"] = False
    intr = LensIntrinsics.load(args.intrinsics) if args.intrinsics else None
    calib = Path(args.calib)
    if calib.exists() and not args.no_load:
        rect = ScreenRectifier.load(calib, intrinsics=intr, **overrides)
        print(f"讀取校正檔 {calib}（{'已鎖定' if rect.locked else '未鎖定'}，mode={rect.mode}）")
    else:
        rect = ScreenRectifier(RectifierConfig(**overrides), intr)
    c = rect.config
    off = c.default_offset_mm()
    print(f"標記 {c.aruco_dict} ids={list(c.marker_ids)} 邊長 {c.marker_size_mm:g} mm，layout={c.layout}，"
          f"預設偏移 ({off[0]:.1f}, {off[1]:.1f}) mm" + (f"，個別偏移 {c.marker_offsets_mm}" if c.marker_offsets_mm else ""))
    if intr is not None or rect.intrinsics is not None:
        hf, vf = (intr or rect.intrinsics).fov_deg
        print(f"鏡頭內參：水平視角 {hf:.1f}°，垂直 {vf:.1f}°")
    return rect


class Rate:
    """指數平均的速率／數值量測。"""

    def __init__(self, alpha: float = 0.1) -> None:
        self.alpha = alpha
        self.value: float | None = None
        self._last: float | None = None

    def tick(self, t: float) -> None:
        if self._last is not None and t > self._last:
            self.add(1.0 / (t - self._last))
        self._last = t

    def add(self, v: float) -> None:
        self.value = v if self.value is None else (1 - self.alpha) * self.value + self.alpha * v


class Preview:
    def __init__(self, args: argparse.Namespace, src, rect: ScreenRectifier) -> None:
        self.args = args
        self.src = src
        self.rect = rect
        self.scale = args.scale
        self.grid = True
        self.overlay = True
        self.help = False
        self.paused = False
        self.blur_on = rect.config.blur_sigma
        self.manual: list[tuple[float, float]] | None = None
        self.frozen: np.ndarray | None = None
        self.mouse = (0, 0)
        self.raw: np.ndarray | None = None
        self.res: RectifyResult | None = None
        self.t_capture_ns = 0
        self.loop_rate = Rate()
        self.proc_ms = Rate()
        self.age_ms = Rate()
        self.frames = 0
        # 合成時間戳記（影片 --fast）跟牆上時鐘無關，age 沒有意義
        self.wall_clock = not getattr(src, "synthetic_ts", False)

    # ---- 共用 ----

    def save(self) -> None:
        if self.rect.homography is None:
            print("還沒有單應性，不存檔")
            return
        self.rect.save(self.args.calib)
        print(f"已存校正檔 {self.args.calib}（state={self.rect.state}，mode={self.rect.mode}）")

    def cam_fps(self) -> float | None:
        v = getattr(self.src, "fps", None)
        return float(v) if v else None

    def status_line(self) -> str:
        r = self.res
        parts = []
        cf = self.cam_fps()
        if cf:
            parts.append(f"cam {cf:4.1f} fps")
        if self.loop_rate.value:
            parts.append(f"loop {self.loop_rate.value:4.1f} fps")
        if self.age_ms.value is not None:
            parts.append(f"age {self.age_ms.value:5.1f} ms")
        if self.proc_ms.value is not None:
            parts.append(f"proc {self.proc_ms.value:4.1f} ms")
        if r is not None:
            s = r.state.upper() + (" MOVED" if r.moved else "")
            if r.reproj_err_px is not None:
                s += f" err {r.reproj_err_px:.2f}px"
            if r.detected:
                s += f" markers {len(r.markers)}/4"
            parts.append(s)
            if r.photo_gain is not None:
                parts.append("gain " + "/".join(f"{g:.2f}" for g in r.photo_gain))
        return " | ".join(parts)

    def step(self) -> bool:
        """讀一張、處理一張。回傳 False 表示來源結束。"""
        f = self.src.read(0.5)
        if f is None:
            return not getattr(self.src, "finished", False)
        res = self.rect.process(f)
        self.raw, self.res, self.t_capture_ns = f.bgr(), res, f.t_capture_ns
        self.frames += 1
        self.loop_rate.tick(time.monotonic())
        self.proc_ms.add(res.t_process_ms)
        if res.note:
            print(f"[{res.note}]")
        return True

    # ---- 不開視窗 ----

    def run_headless(self) -> None:
        a = self.args
        t_end = time.monotonic() + a.seconds if a.seconds else None
        next_print = time.monotonic() + 1.0
        while True:
            if not self.step():
                break
            if self.res is not None and self.wall_clock:
                self.age_ms.add((time.monotonic_ns() - self.t_capture_ns) / 1e6)
            now = time.monotonic()
            if now >= next_print:
                print(self.status_line(), flush=True)
                next_print = now + 1.0
            if (a.frames and self.frames >= a.frames) or (t_end and now >= t_end):
                break
            if a.stop_when_locked and self.rect.locked:
                break
        print(self.status_line())
        if a.snapshot_dir and self.raw is not None:
            self.snapshot()

    # ---- 視窗 ----

    def on_mouse(self, event: int, x: int, y: int, flags: int, param: Any) -> None:
        self.mouse = (x, y)
        if self.manual is None or self.frozen is None:
            return
        if event == cv2.EVENT_LBUTTONDOWN:
            h, w = self.frozen.shape[:2]
            cx, cy = (x + 0.5) / self.scale - 0.5, (y + 0.5) / self.scale - 0.5
            if 0 <= cx < w and 0 <= cy < h:
                self.manual.append((cx, cy))
                print(f"  {ROLE_NAMES[len(self.manual) - 1]} = ({cx:.1f}, {cy:.1f})")
                if len(self.manual) == 4:
                    self.finish_manual()
        elif event == cv2.EVENT_RBUTTONDOWN and self.manual:
            self.manual.pop()

    def finish_manual(self) -> None:
        assert self.manual is not None and self.frozen is not None
        try:
            offsets = self.rect.set_manual_corners(self.manual, image=self.frozen)
        except ValueError as e:
            print(f"手動校正失敗：{e}")
            self.manual = []
            return
        print(f"手動校正完成（mode={self.rect.mode}）")
        for k, (ox, oy) in offsets.items():
            print(f"  {k} 標記偏移 = ({ox:.1f}, {oy:.1f}) mm")
        if not offsets:
            print("  沒看到標記：只用手點的四角（無法偵測鏡頭移動）")
        print("按 s 存檔")
        self.manual = None
        self.frozen = None

    def snapshot(self) -> None:
        d = Path(self.args.snapshot_dir or "logs/camera_preview")
        d.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
        if self.raw is not None:
            cv2.imwrite(str(d / f"{stamp}_raw.png"), self.raw)
            ann = self.raw.copy()
            if self.res is not None:
                self.rect.draw(ann, self.res, grid=self.grid)
            cv2.imwrite(str(d / f"{stamp}_annotated.png"), ann)
        if self.res is not None and self.res.frame is not None:
            cv2.imwrite(str(d / f"{stamp}_screen.png"), self.res.frame.data)
        print(f"快照已存到 {d}/{stamp}_*.png")

    def draw_overlay(self, raw: np.ndarray, screen: np.ndarray | None) -> None:
        """把小地圖 ROI（正規化座標）畫在兩邊：右邊直接畫，左邊用 screen_to_camera 反投影。"""
        if self.rect.homography is None:
            return
        x0, y0, x1, y1 = MINIMAP_ROI
        t = np.linspace(0, 1, 9)
        edge = np.concatenate([
            np.column_stack([x0 + (x1 - x0) * t, np.full_like(t, y0)]),
            np.column_stack([np.full_like(t, x1), y0 + (y1 - y0) * t]),
            np.column_stack([x1 - (x1 - x0) * t, np.full_like(t, y1)]),
            np.column_stack([np.full_like(t, x0), y1 - (y1 - y0) * t]),
        ])
        cam_pts = self.rect.screen_to_camera(edge, normalized=True)
        cv2.polylines(raw, [np.round(cam_pts).astype(np.int32)], True, (255, 0, 255), 2, cv2.LINE_AA)
        if screen is not None:
            w, h = self.rect.config.out_size
            cv2.rectangle(screen, (int(x0 * w), int(y0 * h)), (int(x1 * w), int(y1 * h)), (255, 0, 255), 2)

    def compose(self) -> np.ndarray:
        raw = (self.frozen if self.manual is not None else self.raw)
        assert raw is not None
        raw = raw.copy()
        screen = None
        if self.res is not None and self.res.frame is not None and self.manual is None:
            screen = self.res.frame.data.copy()
        if self.manual is None and self.res is not None:
            self.rect.draw(raw, self.res, grid=self.grid)
            if self.overlay:
                self.draw_overlay(raw, screen)
        if self.manual is not None:
            for i, (x, y) in enumerate(self.manual):
                cv2.drawMarker(raw, (int(round(x)), int(round(y))), (0, 0, 255), cv2.MARKER_CROSS, 24, 2)
                cv2.putText(raw, ROLE_NAMES[i], (int(x) + 8, int(y) - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                            (0, 0, 255), 2, cv2.LINE_AA)
            if len(self.manual) > 1:
                cv2.polylines(raw, [np.round(self.manual).astype(np.int32)], False, (0, 0, 255), 1, cv2.LINE_AA)
            nxt = ROLE_NAMES[len(self.manual)]
            msg = f"MANUAL: click picture corner {nxt}  (right-click undo, Esc cancel)"
            cv2.putText(raw, msg, (12, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 0), 5, cv2.LINE_AA)
            cv2.putText(raw, msg, (12, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2, cv2.LINE_AA)
        h, w = raw.shape[:2]
        left = cv2.resize(raw, (int(w * self.scale), int(h * self.scale)), interpolation=cv2.INTER_AREA)
        lh, lw = left.shape[:2]
        if screen is None:
            ow, oh = self.rect.config.out_size
            right = np.zeros((lh, int(lh * ow / oh), 3), np.uint8)
            cv2.putText(right, "no homography yet" if self.manual is None else "manual calibration",
                        (20, lh // 2), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (180, 180, 180), 2, cv2.LINE_AA)
        else:
            right = cv2.resize(screen, (int(lh * screen.shape[1] / screen.shape[0]), lh), interpolation=cv2.INTER_AREA)
        canvas = np.zeros((lh + HUD_H, lw + right.shape[1], 3), np.uint8)
        canvas[:lh, :lw] = left
        canvas[:lh, lw:] = right
        cv2.line(canvas, (lw, 0), (lw, lh), (80, 80, 80), 1)
        if self.manual is not None:
            self.draw_loupe(canvas, raw)
        hud = self.status_line() + ("  [PAUSED]" if self.paused else "")
        cv2.putText(canvas, hud, (10, lh + 24), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (230, 230, 230), 1, cv2.LINE_AA)
        cv2.putText(canvas, "h help | l lock | u unlock | s save | m manual 4-click | q quit", (10, lh + 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (150, 150, 150), 1, cv2.LINE_AA)
        if self.help:
            box = canvas[10:10 + 26 * len(HELP) + 14, 10:min(canvas.shape[1] - 10, 760)]
            box[:] = (box * 0.25).astype(np.uint8)
            for i, line in enumerate(HELP):
                cv2.putText(canvas, line, (22, 38 + 26 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1,
                            cv2.LINE_AA)
        return canvas

    def draw_loupe(self, canvas: np.ndarray, raw: np.ndarray) -> None:
        """手動點選時，在滑鼠附近顯示 4 倍放大鏡。"""
        mx, my = self.mouse
        cx, cy = int(mx / self.scale), int(my / self.scale)
        r, z = 24, 4
        h, w = raw.shape[:2]
        if not (0 <= cx < w and 0 <= cy < h):
            return
        pad = cv2.copyMakeBorder(raw, r, r, r, r, cv2.BORDER_CONSTANT, value=(0, 0, 0))
        patch = pad[cy:cy + 2 * r + 1, cx:cx + 2 * r + 1]
        big = cv2.resize(patch, None, fx=z, fy=z, interpolation=cv2.INTER_NEAREST)
        c = big.shape[0] // 2
        cv2.line(big, (c, 0), (c, big.shape[0]), (0, 0, 255), 1)
        cv2.line(big, (0, c), (big.shape[1], c), (0, 0, 255), 1)
        bh, bw = big.shape[:2]
        x0 = mx + 30 if mx + 30 + bw < canvas.shape[1] else mx - 30 - bw
        y0 = min(max(0, my - bh // 2), canvas.shape[0] - bh)
        x0 = max(0, x0)
        canvas[y0:y0 + bh, x0:x0 + bw] = big
        cv2.rectangle(canvas, (x0, y0), (x0 + bw - 1, y0 + bh - 1), (255, 255, 255), 1)

    def handle_key(self, key: int) -> bool:
        """回傳 False = 離開。"""
        if key < 0:
            return True
        ch = chr(key) if 0 <= key < 128 else ""
        if self.manual is not None:
            if key == 27:
                print("取消手動校正")
                self.manual, self.frozen = None, None
            elif key in (8, 127) and self.manual:
                self.manual.pop()
            return True
        if ch == "q" or key == 27:
            return False
        if ch == "l":
            print("鎖定" if self.rect.lock() else "還沒有可鎖定的估計（需要四個標記都看得到）")
        elif ch == "u":
            self.rect.unlock()
            print("解除鎖定，重新搜尋標記")
        elif ch == "s":
            self.save()
        elif ch == "r":
            if Path(self.args.calib).exists():
                self.rect.load_calibration(self.args.calib)
                print(f"重讀 {self.args.calib}")
            else:
                print(f"找不到 {self.args.calib}")
        elif ch == "m":
            if self.raw is None:
                return True
            self.frozen = self.raw.copy()
            self.manual = []
            print("手動 4 點校正：依序點畫面的 TL、TR、BR、BL 四個角（點在畫面發光區域的最外緣）")
        elif ch == "p":
            c = self.rect.config
            c.photometric = "none" if c.photometric == "percentile" else "percentile"
            print(f"亮度正規化：{c.photometric}")
        elif ch == "n":
            if self.res is not None and self.res.frame is not None:
                saved = self.rect.config.photometric
                self.rect.set_photometric_reference(self.res.frame.data)
                self.rect.config.photometric = "percentile"
                print(f"已用目前畫面當亮度參考（photometric: {saved} → percentile）")
        elif ch == "b":
            c = self.rect.config
            c.blur_sigma = 0.0 if c.blur_sigma > 0 else (self.blur_on or 0.8)
            print(f"抗摩爾紋模糊 σ = {c.blur_sigma}")
        elif ch == "g":
            self.grid = not self.grid
        elif ch == "o":
            self.overlay = not self.overlay
        elif ch == "w":
            self.snapshot()
        elif ch == " ":
            self.paused = not self.paused
        elif ch == "h":
            self.help = not self.help
        return True

    def run_window(self) -> None:
        cv2.namedWindow(WINDOW, cv2.WINDOW_AUTOSIZE)
        cv2.setMouseCallback(WINDOW, self.on_mouse)
        a = self.args
        t_end = time.monotonic() + a.seconds if a.seconds else None
        while True:
            if not self.paused and self.manual is None and not self.step():
                break
            if self.raw is None:
                if cv2.waitKey(10) in (ord("q"), 27):
                    break
                continue
            canvas = self.compose()
            if self.res is not None and not self.paused and self.manual is None and self.wall_clock:
                self.age_ms.add((time.monotonic_ns() - self.t_capture_ns) / 1e6)
            cv2.imshow(WINDOW, canvas)
            if not self.handle_key(cv2.waitKey(1)):
                break
            if (a.frames and self.frames >= a.frames) or (t_end and time.monotonic() >= t_end):
                break
        cv2.destroyWindow(WINDOW)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="鏡頭預覽：標記偵測、螢幕校正、鎖定與手動 4 點校正")
    ap.add_argument("--device", default="0", help="鏡頭索引或名稱（預設 0）")
    ap.add_argument("--list", action="store_true", help="列出鏡頭後結束")
    ap.add_argument("--video", help="改用影片檔／圖片資料夾當來源")
    ap.add_argument("--loop", action="store_true", help="影片循環播放")
    ap.add_argument("--fast", action="store_true", help="影片盡快播放")
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--height", type=int, default=720)
    ap.add_argument("--fps", type=float, default=30.0)
    ap.add_argument("--calib", default="configs/screen_calib.json", help="校正檔（存在就讀，s 存到這裡）")
    ap.add_argument("--no-load", action="store_true", help="不讀既有校正檔")
    ap.add_argument("--intrinsics", help="鏡頭內參 JSON（tools/calibrate_camera.py 產生）")
    g = ap.add_argument_group("ScreenRectifier 設定（只有指定時才覆寫校正檔裡的值）")
    g.add_argument("--marker-mm", type=float, help="標記黑框邊長 mm")
    g.add_argument("--layout", choices=["corner", "side"], help="標記貼法（決定預設偏移）")
    g.add_argument("--offset-mm", type=float, nargs=2, metavar=("X", "Y"), help="內角 → 畫面角落偏移 mm（往畫面內為正）")
    g.add_argument("--ids", type=int, nargs=4, metavar=("TL", "TR", "BR", "BL"))
    g.add_argument("--out-size", type=parse_size, help="校正後畫面大小，例如 1280x720")
    g.add_argument("--lock-frames", type=int)
    g.add_argument("--motion-px", type=float)
    g.add_argument("--blur", type=float, help="抗摩爾紋 Gaussian σ（0 = 關）")
    g.add_argument("--photometric", choices=["none", "percentile"])
    g.add_argument("--no-auto-relock", action="store_true")
    ap.add_argument("--scale", type=float, default=0.5, help="視窗縮放（預設 0.5，13 吋螢幕放得下兩個畫面）")
    ap.add_argument("--headless", action="store_true", help="不開視窗，只印狀態（SSH 上用）")
    ap.add_argument("--frames", type=int, default=0, help="處理幾張後結束（0 = 不限）")
    ap.add_argument("--seconds", type=float, default=0.0, help="幾秒後結束（0 = 不限）")
    ap.add_argument("--stop-when-locked", action="store_true", help="鎖定後就結束（搭配 --save-on-exit）")
    ap.add_argument("--save-on-exit", action="store_true", help="結束時若有單應性就存校正檔")
    ap.add_argument("--snapshot-dir", help="快照資料夾（預設 logs/camera_preview）；headless 結束時也會存一張")
    args = ap.parse_args(argv)

    if args.list:
        cams = list_cameras()
        if not cams:
            print("system_profiler 沒有列出任何鏡頭")
        for c in cams:
            print(f"[{c.index}] {c.name}  uniqueID={c.unique_id}  model={c.model_id}")
        print("（索引依 uniqueID 排序，跟 OpenCV 一致；以 swift tools/camera_caps.swift 的輸出為準）")
        return 0

    rect = build_rectifier(args)
    if args.video:
        src = VideoFileSource(args.video, loop=args.loop, fast=args.fast)
    else:
        src = CameraSource(args.device, args.width, args.height, args.fps)
    try:
        src.start()
    except (CameraError, FileNotFoundError, ValueError) as e:
        print(e, file=sys.stderr)
        return 2
    if isinstance(src, CameraSource):
        info = src.info or next((c for c in list_cameras() if c.index == src.index), None)
        name = f"[{src.index}] {info.name}" if info else f"index {src.index}"
        print(f"鏡頭：{name}，{src.width}x{src.height}（OpenCV 回報 {src.reported_fps:g} fps）")
    view = Preview(args, src, rect)
    try:
        if args.headless:
            view.run_headless()
        else:
            view.run_window()
    except KeyboardInterrupt:
        pass
    finally:
        src.stop()
    if args.save_on_exit:
        view.save()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
