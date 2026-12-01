"""Minimap route tuning tool: box the minimap on a real frame, click the route to sample its color, watch the mask and detection live, save as a config file.

Usage (from the project root):
    uv run python tools/minimap_tune.py --image shot.png
    uv run python tools/minimap_tune.py --video drive.mp4
    uv run python tools/minimap_tune.py --shm                      # live: shared memory /rpb_frames (rpbridge or simulator)
    uv run python tools/minimap_tune.py --shm opgta6_test --config configs/minimap_gta6.json
    uv run python tools/minimap_tune.py --demo                     # synthetic frame (no game needed)

Mouse (click in either the main window or the zoom window):
    Mode C (default) color sampling: left-click a route pixel to add a sample (5×5 block), right-click undoes the last sample
    Mode R select: left-drag a box around the minimap rectangle
    Mode A arrow: left-click the center of the player arrow
Keyboard:
    c / r / a   switch mode                x   clear color samples
    1 / 2 / 3   color presets gta6_pink / gtav_purple / gtav_yellow
    h           toggle "heading up" / "north up"   k   toggle arrow check (whether the HUD is present)
    [ / ]       meters/pixel −5% / +5%     - / =   route line width −/+
    , / .       arrow fill radius −/+      t   toggle thinning / row scan
    Space       pause/resume (video, shared memory)   n   next frame (when paused)
    s           save                       o   reload file
    q / Esc     quit
"""

from __future__ import annotations

import argparse
import math
import sys
import time
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from opgta6.vision.minimap import (  # noqa: E402
    COLOR_PRESETS,
    DEFAULT_CONFIG_PATH,
    MinimapConfig,
    MinimapResult,
    MinimapRoute,
    demo_route,
    render_demo_frame,
)

MAIN = "minimap_tune"
ZOOM = "minimap_zoom"
PRESET_KEYS = {ord("1"): "gta6_pink", ord("2"): "gtav_purple", ord("3"): "gtav_yellow"}


def hsv_range_from_samples(samples: np.ndarray, h_margin: int = 4, s_margin: int = 25, v_margin: int = 30) -> list[int]:
    """Color samples (N, 3) HSV → [h_lo, s_lo, v_lo, h_hi, s_hi, v_hi]; h_lo > h_hi when the hue wraps past 0 (red, pink)."""
    s = np.asarray(samples, np.float64).reshape(-1, 3)
    h = s[:, 0]
    # hue is circular: compare the "as is" and "shifted by 90" unwrappings and take the narrower range
    best = None
    for shift in (0.0, 90.0):
        hh = np.mod(h + shift, 180.0)
        lo, hi = np.percentile(hh, 2), np.percentile(hh, 98)
        if best is None or hi - lo < best[0]:
            best = (hi - lo, lo - shift, hi - shift)
    _, lo, hi = best
    lo, hi = lo - h_margin, hi + h_margin
    if hi - lo >= 179:
        h_lo, h_hi = 0, 179
    else:
        h_lo, h_hi = int(math.floor(lo)) % 180, int(math.ceil(hi)) % 180
    s_lo = int(max(0, np.percentile(s[:, 1], 2) - s_margin))
    v_lo = int(max(0, np.percentile(s[:, 2], 2) - v_margin))
    return [h_lo, s_lo, v_lo, h_hi, 255, 255]


class Tuner:
    """Window-independent tuning logic (easy to test): mouse/keyboard events → update MinimapConfig; render() produces the two images."""

    def __init__(self, cfg: MinimapConfig, config_path: Path, display_max_w: int = 1280) -> None:
        self.cfg = cfg
        self.config_path = config_path
        self.mm = MinimapRoute(cfg)
        self.mode = "C"
        self.samples: list[np.ndarray] = []
        self.frame: np.ndarray | None = None
        self.result: MinimapResult | None = None
        self.display_max_w = display_max_w
        self.disp_scale = 1.0
        self.drag_start: tuple[int, int] | None = None
        self.drag_now: tuple[int, int] | None = None
        self.zoom_geom: tuple[float, int, int] | None = None  # (zoom factor, ROI top-left x, y)
        self.paused = False
        self.message = "Mode C: click route to sample color; r = select minimap; a = click arrow; s = save"
        self.dirty = True

    # ------------------------------------------------------------ state
    def set_frame(self, bgr: np.ndarray) -> None:
        self.frame = bgr
        h, w = bgr.shape[:2]
        self.disp_scale = min(1.0, self.display_max_w / w)
        self.dirty = True

    def apply_cfg(self, cfg: MinimapConfig, msg: str = "") -> None:
        self.cfg = cfg
        self.mm.set_config(cfg)
        self.dirty = True
        if msg:
            self.message = msg

    def process(self) -> MinimapResult | None:
        if self.frame is None:
            return None
        if self.dirty or self.result is None:
            self.result = self.mm.process(self.frame)
            self.dirty = False
        return self.result

    # ------------------------------------------------------------ coordinate conversion
    def _frame_xy_from_main(self, x: int, y: int) -> tuple[float, float]:
        return x / self.disp_scale, y / self.disp_scale

    def _frame_xy_from_zoom(self, x: int, y: int) -> tuple[float, float] | None:
        if self.zoom_geom is None:
            return None
        z, x0, y0 = self.zoom_geom
        rw = self.mm.roi_px[2] - self.mm.roi_px[0]
        xx = x % int(round(rw * z)) if x >= rw * z else x  # the right half (mask) is clickable too
        return x0 + xx / z, y0 + y / z

    # ------------------------------------------------------------ events
    def sample_at(self, fx: float, fy: float) -> None:
        if self.frame is None:
            return
        h, w = self.frame.shape[:2]
        x, y = int(round(fx)), int(round(fy))
        patch = self.frame[max(0, y - 2) : min(h, y + 3), max(0, x - 2) : min(w, x + 3)]
        if patch.size == 0:
            return
        hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV).reshape(-1, 3)
        self.samples.append(hsv)
        rng = hsv_range_from_samples(np.concatenate(self.samples))
        self.apply_cfg(replace(self.cfg, hsv_ranges=[rng], color_preset="custom"), f"{len(self.samples)} color samples -> HSV {rng}")

    def undo_sample(self) -> None:
        if not self.samples:
            return
        self.samples.pop()
        if self.samples:
            rng = hsv_range_from_samples(np.concatenate(self.samples))
            self.apply_cfg(replace(self.cfg, hsv_ranges=[rng]), f"Undo: {len(self.samples)} samples left -> HSV {rng}")
        else:
            self.message = "Samples cleared (HSV range unchanged)"

    def set_roi_from_frame_rect(self, x0: float, y0: float, x1: float, y1: float) -> None:
        if self.frame is None:
            return
        h, w = self.frame.shape[:2]
        if abs(x1 - x0) < 8 or abs(y1 - y0) < 8:
            return
        roi = (min(x0, x1) / w, min(y0, y1) / h, max(x0, x1) / w, max(y0, y1) / h)
        roi = tuple(round(min(1.0, max(0.0, v)), 4) for v in roi)
        self.apply_cfg(replace(self.cfg, roi=roi), f"ROI = {roi}")

    def set_arrow_from_frame(self, fx: float, fy: float) -> None:
        if self.frame is None:
            return
        self.process()
        x0, y0, x1, y1 = self.mm.roi_px
        ax = round(min(1.0, max(0.0, (fx - x0) / max(1, x1 - x0))), 4)
        ay = round(min(1.0, max(0.0, (fy - y0) / max(1, y1 - y0))), 4)
        self.apply_cfg(replace(self.cfg, arrow_xy=(ax, ay)), f"Arrow = ({ax}, {ay}) (normalized in ROI)")

    def on_mouse(self, win: str, event: int, x: int, y: int, flags: int = 0) -> None:
        if win == MAIN:
            fx, fy = self._frame_xy_from_main(x, y)
        else:
            p = self._frame_xy_from_zoom(x, y)
            if p is None:
                return
            fx, fy = p
        if self.mode == "R" and win == MAIN:
            if event == cv2.EVENT_LBUTTONDOWN:
                self.drag_start = (x, y)
                self.drag_now = (x, y)
            elif event == cv2.EVENT_MOUSEMOVE and self.drag_start is not None:
                self.drag_now = (x, y)
            elif event == cv2.EVENT_LBUTTONUP and self.drag_start is not None:
                sx, sy = self._frame_xy_from_main(*self.drag_start)
                self.set_roi_from_frame_rect(sx, sy, fx, fy)
                self.drag_start = self.drag_now = None
            return
        if event == cv2.EVENT_LBUTTONDOWN:
            if self.mode == "C":
                self.sample_at(fx, fy)
            elif self.mode == "A":
                self.set_arrow_from_frame(fx, fy)
        elif event == cv2.EVENT_RBUTTONDOWN and self.mode == "C":
            self.undo_sample()

    def on_key(self, k: int) -> bool:
        """Returns False to quit."""
        c = self.cfg
        if k in (ord("q"), 27):
            return False
        if k == ord("c"):
            self.mode, self.message = "C", "Mode C: left-click route to sample color, right-click to undo"
        elif k == ord("r"):
            self.mode, self.message = "R", "Mode R: drag a box around the minimap"
        elif k == ord("a"):
            self.mode, self.message = "A", "Mode A: click the center of the player arrow"
        elif k == ord("x"):
            self.samples.clear()
            self.message = "Color samples cleared"
        elif k in PRESET_KEYS:
            cfg = replace(c)
            cfg.apply_preset(PRESET_KEYS[k])
            self.samples.clear()
            self.apply_cfg(cfg, f"Color preset {cfg.color_preset}: {cfg.hsv_ranges}")
        elif k == ord("h"):
            self.apply_cfg(replace(c, heading_up=not c.heading_up), f"heading_up = {not c.heading_up}")
        elif k == ord("k"):
            self.apply_cfg(replace(c, arrow_check=not c.arrow_check), f"arrow_check = {not c.arrow_check}")
        elif k == ord("t"):
            m = "rows" if c.method == "thin" else "thin"
            self.apply_cfg(replace(c, method=m), f"method = {m}")
        elif k in (ord("["), ord("]")):
            f = 0.95 if k == ord("[") else 1.05
            v = round(c.m_per_px * f, 4)
            self.apply_cfg(replace(c, m_per_px=v), f"m_per_px = {v} ({c.ref_height}p frame)")
        elif k in (ord("-"), ord("=")):
            d = -0.001 if k == ord("-") else 0.001
            v = round(max(0.002, c.route_width_frac + d), 4)
            self.apply_cfg(replace(c, route_width_frac=v), f"route_width_frac = {v}")
        elif k in (ord(","), ord(".")):
            d = -0.002 if k == ord(",") else 0.002
            v = round(max(0.0, c.arrow_fill_frac + d), 4)
            self.apply_cfg(replace(c, arrow_fill_frac=v), f"arrow_fill_frac = {v}")
        elif k == ord(" "):
            self.paused = not self.paused
            self.message = "Paused" if self.paused else "Running"
        elif k == ord("s"):
            p = self.cfg.save(self.config_path)
            self.message = f"Saved {p}"
            print(f"[minimap_tune] saved {p}")
        elif k == ord("o"):
            if self.config_path.exists():
                self.apply_cfg(MinimapConfig.load(self.config_path), f"Reloaded {self.config_path}")
        return True

    # ------------------------------------------------------------ drawing
    def render(self) -> tuple[np.ndarray, np.ndarray]:
        assert self.frame is not None
        r = self.process()
        main = self.mm.draw(self.frame.copy(), r)
        if self.disp_scale != 1.0:
            main = cv2.resize(main, None, fx=self.disp_scale, fy=self.disp_scale, interpolation=cv2.INTER_AREA)
        if self.drag_start is not None and self.drag_now is not None:
            cv2.rectangle(main, self.drag_start, self.drag_now, (0, 255, 255), 1)
        lines = [
            f"mode {self.mode} | preset {self.cfg.color_preset} | HSV {self.cfg.hsv_ranges} | heading_up {self.cfg.heading_up}",
            f"m/px {self.cfg.m_per_px} @{self.cfg.ref_height}p | width {self.cfg.route_width_frac} | arrow {self.cfg.arrow_xy} | fill {self.cfg.arrow_fill_frac}",
            MinimapRoute.summary(r) + (f"  {r.ms:.1f} ms" if r else ""),
        ]
        for i, t in enumerate(lines):
            y = 18 + 18 * i
            cv2.putText(main, t, (8, y), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 3, cv2.LINE_AA)
            cv2.putText(main, t, (8, y), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
        return main, self.render_zoom(r)

    def render_zoom(self, r: MinimapResult) -> np.ndarray:
        x0, y0, x1, y1 = self.mm.roi_px
        roi = self.frame[y0:y1, x0:x1]
        rh, rw = roi.shape[:2]
        z = max(1.0, min(4.0, 420.0 / max(rh, 1)))
        self.zoom_geom = (z, x0, y0)
        big = cv2.resize(roi, None, fx=z, fy=z, interpolation=cv2.INTER_NEAREST)
        # right half: mask (gray = color match, green = selected route)
        vis = np.zeros_like(roi)
        sc = self.mm.scale
        if r is not None and r.color_mask is not None:
            cm = cv2.resize(r.color_mask, (rw, rh), interpolation=cv2.INTER_NEAREST) if sc != 1.0 else r.color_mask
            vis[cm > 0] = (110, 110, 110)
        if r is not None and r.mask is not None:
            rm = cv2.resize(r.mask, (rw, rh), interpolation=cv2.INTER_NEAREST) if sc != 1.0 else r.mask
            vis[rm > 0] = (0, 200, 0)
        bigm = cv2.resize(vis, None, fx=z, fy=z, interpolation=cv2.INTER_NEAREST)
        for img in (big, bigm):
            ax, ay = (r.arrow_px[0] - x0) * z, (r.arrow_px[1] - y0) * z
            cv2.drawMarker(img, (int(ax), int(ay)), (255, 255, 255), cv2.MARKER_CROSS, 14, 1)
            fill = self.cfg.arrow_fill_frac * self.frame.shape[0] * z
            cv2.circle(img, (int(ax), int(ay)), max(1, int(fill)), (255, 255, 0), 1)
            if r.found and r.route_px is not None:
                pts = np.round((r.route_px - np.array([x0, y0])) * z).astype(np.int32).reshape(-1, 1, 2)
                cv2.polylines(img, [pts], False, (0, 0, 255), 2, cv2.LINE_AA)
                for s_m, col in ((self.cfg.near_m, (0, 255, 255)), (self.cfg.far_m, (255, 128, 0))):
                    p = self.mm._route_px_at(r, s_m)
                    if p is not None:
                        cv2.circle(img, (int((p[0] - x0) * z), int((p[1] - y0) * z)), 5, col, -1)
        out = np.hstack([big, bigm])
        for i, t in enumerate([self.message, "C color  R select  A arrow | 1/2/3 presets  h rotate  [ ] scale  -/= width  ,/. fill | s save  q quit"]):
            y = out.shape[0] - 10 - 18 * (1 - i)
            cv2.putText(out, _ascii(t), (6, y), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 0, 0), 3, cv2.LINE_AA)
            cv2.putText(out, _ascii(t), (6, y), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1, cv2.LINE_AA)
        return out


def _ascii(s: str) -> str:
    """OpenCV's Hershey fonts are ASCII-only: non-ASCII messages go to the terminal, and only the ASCII part stays on screen."""
    return "".join(ch if ord(ch) < 128 else "" for ch in s).strip() or "-"


# ====================================================================== image sources
class Source:
    def __init__(self, args: argparse.Namespace) -> None:
        self.kind = "image"
        self.cap = None
        self.reader = None
        self.img: np.ndarray | None = None
        self.t0 = time.monotonic()
        if args.image:
            self.img = cv2.imread(args.image)
            if self.img is None:
                sys.exit(f"cannot read image {args.image}")
        elif args.video:
            self.kind = "video"
            self.cap = cv2.VideoCapture(args.video)
            if not self.cap.isOpened():
                sys.exit(f"cannot open video {args.video}")
        elif args.shm is not None:
            from opgta6.ipc.shm import FrameRingReader

            self.kind = "shm"
            self.reader = FrameRingReader(args.shm)
            print(f"[minimap_tune] waiting for shared memory /{args.shm} …")
            if not self.reader.open(wait_s=10.0):
                sys.exit(f"shared memory /{args.shm} not found (is rpbridge or the simulator running?)")
        else:
            self.kind = "demo"

    def read(self, paused: bool, step: bool = False) -> np.ndarray | None:
        if self.kind == "image":
            return self.img
        if self.kind == "demo":
            if paused and self.img is not None and not step:
                return self.img
            t = time.monotonic() - self.t0
            kind = ("right_turn", "left_curve", "left_turn", "straight")[int(t / 4.0) % 4]
            self.img = render_demo_frame(demo_route(kind))
            return self.img
        if paused and not step and self.img is not None:
            return self.img
        if self.kind == "video":
            ok, img = self.cap.read()
            if not ok:
                self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                ok, img = self.cap.read()
            if ok:
                self.img = img
            return self.img
        f = self.reader.wait(0.1)
        if f is not None:
            self.img = f.bgr().copy()
        return self.img


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group()
    src.add_argument("--image", help="screenshot (png/jpg)")
    src.add_argument("--video", help="recording")
    src.add_argument("--shm", nargs="?", const="rpb_frames", default=None, metavar="NAME", help="shared memory name (default rpb_frames)")
    src.add_argument("--demo", action="store_true", help="synthetic frame")
    ap.add_argument("--config", default=str(DEFAULT_CONFIG_PATH), help="config file to read/write (.json or .toml)")
    ap.add_argument("--preset", choices=sorted(COLOR_PRESETS), help="starting color preset (overrides the config file)")
    ap.add_argument("--max-width", type=int, default=1280, help="max main window width (large frames are scaled down)")
    ap.add_argument("--selftest", action="store_true", help="no window: simulate a few actions and print the result (for checking)")
    # arguments shared with the other tools (this tool sends no commands)
    ap.add_argument("--cmd-port", type=int, default=None)
    ap.add_argument("--telem-port", type=int, default=None)
    args = ap.parse_args()

    cfg_path = Path(args.config)
    if not cfg_path.is_absolute():
        cfg_path = ROOT / cfg_path
    cfg = MinimapConfig.load(cfg_path) if cfg_path.exists() else MinimapConfig()
    if args.preset:
        cfg.apply_preset(args.preset)
    tuner = Tuner(cfg, cfg_path, args.max_width)

    if args.selftest:
        return _selftest(tuner)

    source = Source(args)
    cv2.namedWindow(MAIN, cv2.WINDOW_AUTOSIZE)
    cv2.namedWindow(ZOOM, cv2.WINDOW_AUTOSIZE)
    cv2.setMouseCallback(MAIN, lambda e, x, y, f, p: tuner.on_mouse(MAIN, e, x, y, f))
    cv2.setMouseCallback(ZOOM, lambda e, x, y, f, p: tuner.on_mouse(ZOOM, e, x, y, f))
    print(__doc__)
    last_msg = ""
    step = False
    while True:
        img = source.read(tuner.paused, step)
        step = False
        if img is None:
            if cv2.waitKey(30) & 0xFF in (ord("q"), 27):
                break
            continue
        if img is not tuner.frame:
            tuner.set_frame(img)
        main_img, zoom_img = tuner.render()
        cv2.imshow(MAIN, main_img)
        cv2.imshow(ZOOM, zoom_img)
        if tuner.message != last_msg:
            print(f"[minimap_tune] {tuner.message}")
            last_msg = tuner.message
        k = cv2.waitKey(15 if source.kind in ("video", "shm", "demo") else 30) & 0xFF
        if k == 255:
            continue
        if k == ord("n"):
            step = True
            continue
        if not tuner.on_key(k):
            break
    cv2.destroyAllWindows()
    return 0


def _selftest(tuner: Tuner) -> int:
    """On a synthetic frame: box the ROI, click the arrow, sample color on the route → save to a temp file → read back to confirm."""
    import tempfile

    cfg0 = MinimapConfig()
    img = render_demo_frame(demo_route("right_turn"), cfg=cfg0)
    tuner.set_frame(img)
    h, w = img.shape[:2]
    x0, y0, x1, y1 = (cfg0.roi[0] * w, cfg0.roi[1] * h, cfg0.roi[2] * w, cfg0.roi[3] * h)
    tuner.on_key(ord("r"))
    s = tuner.disp_scale
    tuner.on_mouse(MAIN, cv2.EVENT_LBUTTONDOWN, int(x0 * s), int(y0 * s))
    tuner.on_mouse(MAIN, cv2.EVENT_LBUTTONUP, int(x1 * s), int(y1 * s))
    tuner.on_key(ord("2"))  # deliberately switch to the wrong preset
    assert not tuner.process().found
    tuner.on_key(ord("c"))
    ax = x0 + cfg0.arrow_xy[0] * (x1 - x0)
    ay = y0 + cfg0.arrow_xy[1] * (y1 - y0)
    mpp = cfg0.m_per_px * cfg0.ref_height / h
    for d in (30.0, 45.0, 60.0):  # sample on the route (straight ahead of the arrow)
        tuner.on_mouse(MAIN, cv2.EVENT_LBUTTONDOWN, int(ax * s), int((ay - d / mpp) * s))
    r = tuner.process()
    main_img, zoom_img = tuner.render()
    with tempfile.TemporaryDirectory() as td:
        tuner.config_path = Path(td) / "minimap.json"
        tuner.on_key(ord("s"))
        back = MinimapConfig.load(tuner.config_path)
    print(f"[selftest] HSV {tuner.cfg.hsv_ranges}  {MinimapRoute.summary(r)}  main {main_img.shape} zoom {zoom_img.shape}")
    ok = r.found and r.turn_ahead == -1 and back.hsv_ranges == tuner.cfg.hsv_ranges
    print("[selftest] OK" if ok else "[selftest] FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
