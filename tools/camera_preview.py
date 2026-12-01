#!/usr/bin/env python3
"""Camera preview: the raw camera image on the left (markers, screen quadrilateral, grid), the rectified screen image on the right.

Usage (from the project root):
    uv run python tools/camera_preview.py                                # camera 0, reads/writes configs/screen_calib.json
    uv run python tools/camera_preview.py --device FaceTime --marker-mm 60 --layout side
    uv run python tools/camera_preview.py --intrinsics configs/camera_intrinsics.json
    uv run python tools/camera_preview.py --video rec.mov --loop         # use a recording when there is no camera
    uv run python tools/camera_preview.py --headless --seconds 15 --save-on-exit   # SSH / no window: save after locking
    uv run python tools/camera_preview.py --list                         # list cameras

Keys:
    l lock now        u unlock (search again)       s save calibration      r reload calibration
    m manual 4-point calibration: click the screen's TL, TR, BR, BL corners in order (right-click or Backspace steps back, Esc cancels);
      if markers are visible it also computes each marker's exact offset, so after saving the markers alone can rebuild it
    p brightness normalization on/off  n use the current frame as brightness reference  b anti-moiré blur on/off  g grid  o minimap ROI overlay
    w save a snapshot to logs/camera_preview/       space pause      h help          q/Esc quit

HUD: cam = actual camera frame rate; loop = preview loop frame rate; age = time from grab to display (excluding TV and camera latency);
proc = ScreenRectifier processing time.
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
MINIMAP_ROI = (0.015, 0.73, 0.175, 0.97)  # docs/ARCHITECTURE.md: normalized range of the simulator minimap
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
        raise argparse.ArgumentTypeError("format is WxH, e.g. 1280x720") from e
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
        print(f"loaded calibration {calib} ({'locked' if rect.locked else 'unlocked'}, mode={rect.mode})")
    else:
        rect = ScreenRectifier(RectifierConfig(**overrides), intr)
    c = rect.config
    off = c.default_offset_mm()
    print(f"markers {c.aruco_dict} ids={list(c.marker_ids)} side {c.marker_size_mm:g} mm, layout={c.layout}, "
          f"default offset ({off[0]:.1f}, {off[1]:.1f}) mm" + (f", per-marker offsets {c.marker_offsets_mm}" if c.marker_offsets_mm else ""))
    if intr is not None or rect.intrinsics is not None:
        hf, vf = (intr or rect.intrinsics).fov_deg
        print(f"camera intrinsics: horizontal FOV {hf:.1f}°, vertical {vf:.1f}°")
    return rect


class Rate:
    """Exponentially averaged rate/value measurement."""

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
        # synthetic timestamps (video --fast) are unrelated to the wall clock, so age is meaningless
        self.wall_clock = not getattr(src, "synthetic_ts", False)

    # ---- shared ----

    def save(self) -> None:
        if self.rect.homography is None:
            print("no homography yet, not saving")
            return
        self.rect.save(self.args.calib)
        print(f"saved calibration {self.args.calib} (state={self.rect.state}, mode={self.rect.mode})")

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
        """Read one frame and process it. Returns False when the source has ended."""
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

    # ---- headless ----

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

    # ---- window ----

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
            print(f"manual calibration failed: {e}")
            self.manual = []
            return
        print(f"manual calibration done (mode={self.rect.mode})")
        for k, (ox, oy) in offsets.items():
            print(f"  {k} marker offset = ({ox:.1f}, {oy:.1f}) mm")
        if not offsets:
            print("  no markers seen: using only the clicked corners (camera movement cannot be detected)")
        print("press s to save")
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
        print(f"snapshot saved to {d}/{stamp}_*.png")

    def draw_overlay(self, raw: np.ndarray, screen: np.ndarray | None) -> None:
        """Draw the minimap ROI (normalized coordinates) on both sides: directly on the right, back-projected with screen_to_camera on the left."""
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
        """4x magnifier near the mouse during manual clicking."""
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
        """Returns False = quit."""
        if key < 0:
            return True
        ch = chr(key) if 0 <= key < 128 else ""
        if self.manual is not None:
            if key == 27:
                print("manual calibration cancelled")
                self.manual, self.frozen = None, None
            elif key in (8, 127) and self.manual:
                self.manual.pop()
            return True
        if ch == "q" or key == 27:
            return False
        if ch == "l":
            print("locked" if self.rect.lock() else "no estimate to lock yet (all four markers must be visible)")
        elif ch == "u":
            self.rect.unlock()
            print("unlocked, searching for markers again")
        elif ch == "s":
            self.save()
        elif ch == "r":
            if Path(self.args.calib).exists():
                self.rect.load_calibration(self.args.calib)
                print(f"reloaded {self.args.calib}")
            else:
                print(f"not found: {self.args.calib}")
        elif ch == "m":
            if self.raw is None:
                return True
            self.frozen = self.raw.copy()
            self.manual = []
            print("manual 4-point calibration: click the screen's TL, TR, BR, BL corners in order (on the outermost edge of the lit area)")
        elif ch == "p":
            c = self.rect.config
            c.photometric = "none" if c.photometric == "percentile" else "percentile"
            print(f"brightness normalization: {c.photometric}")
        elif ch == "n":
            if self.res is not None and self.res.frame is not None:
                saved = self.rect.config.photometric
                self.rect.set_photometric_reference(self.res.frame.data)
                self.rect.config.photometric = "percentile"
                print(f"using the current frame as brightness reference (photometric: {saved} → percentile)")
        elif ch == "b":
            c = self.rect.config
            c.blur_sigma = 0.0 if c.blur_sigma > 0 else (self.blur_on or 0.8)
            print(f"anti-moiré blur σ = {c.blur_sigma}")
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
    ap = argparse.ArgumentParser(description="camera preview: marker detection, screen rectification, locking and manual 4-point calibration")
    ap.add_argument("--device", default="0", help="camera index or name (default 0)")
    ap.add_argument("--list", action="store_true", help="list cameras and exit")
    ap.add_argument("--video", help="use a video file / image folder as the source")
    ap.add_argument("--loop", action="store_true", help="loop the video")
    ap.add_argument("--fast", action="store_true", help="play the video as fast as possible")
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--height", type=int, default=720)
    ap.add_argument("--fps", type=float, default=30.0)
    ap.add_argument("--calib", default="configs/screen_calib.json", help="calibration file (read if it exists; s saves here)")
    ap.add_argument("--no-load", action="store_true", help="do not read an existing calibration file")
    ap.add_argument("--intrinsics", help="camera intrinsics JSON (from tools/calibrate_camera.py)")
    g = ap.add_argument_group("ScreenRectifier settings (override the calibration file only when given)")
    g.add_argument("--marker-mm", type=float, help="marker black border side in mm")
    g.add_argument("--layout", choices=["corner", "side"], help="marker placement (sets the default offset)")
    g.add_argument("--offset-mm", type=float, nargs=2, metavar=("X", "Y"), help="inner corner → screen corner offset in mm (positive into the screen)")
    g.add_argument("--ids", type=int, nargs=4, metavar=("TL", "TR", "BR", "BL"))
    g.add_argument("--out-size", type=parse_size, help="rectified image size, e.g. 1280x720")
    g.add_argument("--lock-frames", type=int)
    g.add_argument("--motion-px", type=float)
    g.add_argument("--blur", type=float, help="anti-moiré Gaussian σ (0 = off)")
    g.add_argument("--photometric", choices=["none", "percentile"])
    g.add_argument("--no-auto-relock", action="store_true")
    ap.add_argument("--scale", type=float, default=0.5, help="window scale (default 0.5, fits both images on a 13-inch screen)")
    ap.add_argument("--headless", action="store_true", help="no window, print status only (for SSH)")
    ap.add_argument("--frames", type=int, default=0, help="exit after this many frames (0 = unlimited)")
    ap.add_argument("--seconds", type=float, default=0.0, help="exit after this many seconds (0 = unlimited)")
    ap.add_argument("--stop-when-locked", action="store_true", help="exit once locked (use with --save-on-exit)")
    ap.add_argument("--save-on-exit", action="store_true", help="on exit, save the calibration file if there is a homography")
    ap.add_argument("--snapshot-dir", help="snapshot folder (default logs/camera_preview); headless also saves one on exit")
    args = ap.parse_args(argv)

    if args.list:
        cams = list_cameras()
        if not cams:
            print("system_profiler listed no cameras")
        for c in cams:
            print(f"[{c.index}] {c.name}  uniqueID={c.unique_id}  model={c.model_id}")
        print("(indices sorted by uniqueID, same as OpenCV; the output of swift tools/camera_caps.swift is authoritative)")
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
        print(f"camera: {name}, {src.width}x{src.height} (OpenCV reports {src.reported_fps:g} fps)")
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
