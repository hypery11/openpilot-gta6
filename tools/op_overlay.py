#!/usr/bin/env python3
"""Run the openpilot driving model on video or live shared-memory frames and write/show a comma-style overlay.

Video (resampled to 20 Hz by timestamp; with ffmpeg it decodes straight to NV12, so YUV never round-trips through RGB):

    uv run tools/op_overlay.py clip.mp4 --hfov 70 --height 1.3 --pitch 2 --out logs/op.mp4
    uv run tools/op_overlay.py fcamera.hevc --cam comma-os04c10 --pitch -1.69 --yaw -0.37 \\
        --save-frames logs/openpilot_samples --save-at 12,25,57

Live (/rpb_frames written by rpbridge or opgta6.sim):

    uv run tools/op_overlay.py --shm rpb_frames --show --hfov 70 --pitch 3

--show window keys: q quit, space pause, w/s pitch ±0.25°, a/d yaw ±0.25°, [/] HFOV ±1°,
-/= height ±0.05 m, v show the model crop boxes and horizon, r reset recurrent state, p print the current camera parameters.

On exit it prints: inference time, the camera height estimated by the model, and the suggested pitch / yaw from the pose (same as openpilot calibrationd).
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Iterator

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import cv2  # noqa: E402

from opgta6.models.op_draw import draw_model_inputs, summarize  # noqa: E402
from opgta6.models.openpilot import BACKENDS, DEFAULT_MODEL_PATH, CameraModel, OpenpilotDriver  # noqa: E402
from opgta6.protocol import FMT_BGR24, FMT_NV12  # noqa: E402
from opgta6.types import Frame  # noqa: E402

DT = 0.05  # model runs at 20 Hz
PRESETS = ("hfov", "comma-os04c10", "comma-ar0231", "gta-chase", "gta-hood")


# ---------------------------------------------------------------------------
# Video source
# ---------------------------------------------------------------------------
def probe(path: Path) -> tuple[int, int, float | None]:
    """(width, height, fps); a raw .hevc stream has no timing → fps None."""
    if shutil.which("ffprobe"):
        out = subprocess.run(
            ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
             "stream=width,height,avg_frame_rate,r_frame_rate", "-of", "json", str(path)],
            capture_output=True, text=True, check=True,
        ).stdout
        s = json.loads(out)["streams"][0]
        fps = None
        if path.suffix.lower() not in (".hevc", ".h265", ".264", ".h264"):
            num, den = (int(x) for x in s.get("avg_frame_rate", "0/1").split("/"))
            fps = num / den if num and den else None
        return int(s["width"]), int(s["height"]), fps
    cap = cv2.VideoCapture(str(path))
    w, h, fps = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)), cap.get(cv2.CAP_PROP_FPS)
    cap.release()
    return w, h, (fps or None)


def iter_video(path: Path, fps: float, start_s: float, decoder: str) -> Iterator[tuple[float, Frame]]:
    """Yield (time in seconds, Frame) in order. ffmpeg → NV12 (raw YUV); cv2 → BGR."""
    w, h, _ = probe(path)
    use_ffmpeg = decoder == "ffmpeg" or (decoder == "auto" and shutil.which("ffmpeg"))
    i = 0
    if use_ffmpeg:
        cmd = ["ffmpeg", "-v", "error"]
        if start_s > 0 and path.suffix.lower() not in (".hevc", ".h265"):
            cmd += ["-ss", f"{start_s:.3f}"]
        cmd += ["-i", str(path), "-f", "rawvideo", "-pix_fmt", "nv12", "-"]
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE)
        size = w * h * 3 // 2
        skip = int(round(start_s * fps)) if path.suffix.lower() in (".hevc", ".h265") else 0
        try:
            while True:
                buf = proc.stdout.read(size)
                if len(buf) < size:
                    break
                if i < skip:
                    i += 1
                    continue
                t = (i - skip) / fps + start_s
                yield t, Frame(i, int(t * 1e9), w, h, FMT_NV12, np.frombuffer(buf, np.uint8).reshape(h * 3 // 2, w),
                               path.name, i)
                i += 1
        finally:
            proc.kill()
            proc.wait()
        return
    cap = cv2.VideoCapture(str(path))
    if start_s > 0:
        cap.set(cv2.CAP_PROP_POS_MSEC, start_s * 1e3)
    while True:
        ok, bgr = cap.read()
        if not ok:
            break
        t = start_s + i / fps
        yield t, Frame(i, int(t * 1e9), bgr.shape[1], bgr.shape[0], FMT_BGR24, bgr, path.name, i)
        i += 1
    cap.release()


def resample_20hz(frames: Iterator[tuple[float, Frame]]) -> Iterator[tuple[float, Frame]]:
    """Take only the first frame in each 50 ms bin (evenly spaced for 20/40/60 fps sources; 30 fps gives ±17 ms jitter)."""
    last_bin = None
    for t, f in frames:
        b = math.floor(t / DT + 1e-6)
        if last_bin is None or b > last_bin:
            last_bin = b
            yield t, f


def iter_shm(name: str) -> Iterator[tuple[float, Frame]]:
    from opgta6.ipc.shm import FrameRingReader

    r = FrameRingReader(name)
    if not r.open(wait_s=5.0):
        raise SystemExit(f"shared memory /{name} not found (is rpbridge or opgta6.sim running?)")
    print(f"shm /{name}: source={r.source} {r.max_w}x{r.max_h}")
    t0 = None
    try:
        while True:
            f = r.wait(timeout_s=0.5)
            if f is None:
                if not r.writer_alive():
                    print("writer stopped")
                    return
                continue
            t0 = f.t_capture_ns if t0 is None else t0
            yield (f.t_capture_ns - t0) * 1e-9, f
    finally:
        r.close()


# ---------------------------------------------------------------------------
def build_camera(args: argparse.Namespace, w: int, h: int) -> CameraModel:
    over = {k: v for k, v in (("height_m", args.height), ("pitch_deg", args.pitch), ("yaw_deg", args.yaw),
                               ("roll_deg", args.roll)) if v is not None}
    if args.cam == "comma-os04c10":
        cam = CameraModel.comma_os04c10(**over).scaled(w, h)
    elif args.cam == "comma-ar0231":
        cam = CameraModel.comma_ar0231(**over).scaled(w, h)
    elif args.cam == "gta-chase":
        cam = CameraModel.gta_chase(w, h, **over)
    elif args.cam == "gta-hood":
        cam = CameraModel.gta_hood(w, h, **over)
    else:
        cam = CameraModel.from_hfov(w, h, args.hfov if args.hfov is not None else 70.0, **over)
    if args.hfov is not None and args.cam != "hfov":
        cam = CameraModel.from_hfov(w, h, args.hfov, height_m=cam.height_m, roll_deg=cam.roll_deg,
                                    pitch_deg=cam.pitch_deg, yaw_deg=cam.yaw_deg, name=cam.name)
    return cam


def open_writer(path: Path, w: int, h: int) -> cv2.VideoWriter:
    path.parent.mkdir(parents=True, exist_ok=True)
    for fourcc in ("avc1", "mp4v"):
        wr = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*fourcc), 1.0 / DT, (w, h))
        if wr.isOpened():
            return wr
    raise RuntimeError(f"cannot create output video {path}")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("video", nargs="?", type=Path, help="video file (mp4 / mkv / hevc …)")
    ap.add_argument("--shm", help="read the live shared-memory frame ring instead (e.g. rpb_frames)")
    ap.add_argument("--cmd-port", type=int, help="(common ARCHITECTURE argument; this tool sends no commands, ignored)")
    ap.add_argument("--telem-port", type=int, help="(common ARCHITECTURE argument; this tool receives no telemetry, ignored)")
    ap.add_argument("--model", type=Path, default=DEFAULT_MODEL_PATH)
    ap.add_argument("--backend", default="ort-cpu", choices=BACKENDS)
    ap.add_argument("--cam", default="hfov", choices=PRESETS, help="camera preset (hfov = use --hfov only)")
    ap.add_argument("--hfov", type=float, help="horizontal FOV of the source image (degrees), default 70")
    ap.add_argument("--height", type=float, help="camera height above ground in m (for drawing the path), default 1.22")
    ap.add_argument("--pitch", type=float, help="pitch (degrees, + = looking down)")
    ap.add_argument("--yaw", type=float, help="yaw (degrees, + = camera turned left, vanishing point right of center)")
    ap.add_argument("--roll", type=float, help="roll (degrees)")
    ap.add_argument("--latency", type=float, default=0.2, help="total capture → game response latency in s (action_t)")
    ap.add_argument("--v-ego", type=float, help="known constant speed in m/s (for curvature; also used on exit to suggest --hfov)")
    ap.add_argument("--v-source", default="pose", choices=("pose", "plan"))
    ap.add_argument("--src-fps", type=float, help="source fps (default 20 for raw .hevc)")
    ap.add_argument("--decoder", default="auto", choices=("auto", "ffmpeg", "cv2"))
    ap.add_argument("--start", type=float, default=0.0, help="start at this second")
    ap.add_argument("--duration", type=float, help="process at most this many seconds")
    ap.add_argument("--out", type=Path, help="output overlay video (20 fps)")
    ap.add_argument("--out-scale", type=float, default=1.0, help="output video scale")
    ap.add_argument("--show", action="store_true", help="open a live window (parameters adjustable with keys)")
    ap.add_argument("--views", action="store_true", help="draw the model's narrow / wide crop boxes and the horizon")
    ap.add_argument("--path-style", default="accel", choices=("accel", "stock"))
    ap.add_argument("--save-frames", type=Path, help="folder for extra overlay PNGs")
    ap.add_argument("--save-at", help="time points to save (seconds, comma-separated)")
    ap.add_argument("--save-every", type=float, help="save one frame every this many seconds")
    ap.add_argument("--save-inputs", action="store_true", help="when saving, also save the two views the model actually sees")
    ap.add_argument("--log", type=Path, help="write a per-step summary as JSONL")
    args = ap.parse_args(argv)

    if (args.video is None) == (args.shm is None):
        ap.error("give a video file or --shm (one of the two)")

    if args.video is not None:
        w, h, fps = probe(args.video)
        fps = args.src_fps or fps or 20.0
        frames = resample_20hz(iter_video(args.video, fps, args.start, args.decoder))
        print(f"{args.video.name}: {w}x{h} @ {fps:.2f} fps → 20 Hz")
    else:
        frames = resample_20hz(iter_shm(args.shm))  # rpbridge may run at 60 fps: take the newest frame every 50 ms
        w = h = None

    drv: OpenpilotDriver | None = None
    writer = None
    save_at = sorted(float(x) for x in args.save_at.split(",")) if args.save_at else []
    next_save = args.start if args.save_every else None
    if args.log:
        args.log.parent.mkdir(parents=True, exist_ok=True)
    log_f = args.log.open("w") if args.log else None
    stats: dict[str, list] = {"inf": [], "pre": [], "h": [], "cal": [], "v": []}
    paused = False
    show_views = args.views
    n = 0
    t_start = time.perf_counter()

    try:
        for t, frame in frames:
            if args.duration is not None and t - args.start > args.duration:
                break
            if drv is None:
                w, h = frame.width, frame.height
                cam = build_camera(args, w, h)
                drv = OpenpilotDriver(args.model, cam, args.backend, latency_s=args.latency, v_ego_source=args.v_source)
                print(f"camera: {json.dumps(cam.to_dict())}")
                if args.shm:
                    print(f"warm-up {drv.warmup():.1f} s (compile / JIT)")
                print(f"model: sha256 {drv.model_info.get('sha256', '?')[:12]}…  backend {drv.runner.name}")
            res = drv.step(frame, v_ego=args.v_ego, t_ns=int(t * 1e9) if args.video is not None else None)
            if n == 0:
                cov = drv.packer.coverage
                print(f"model view coverage: narrow {cov[0]:.0%}  wide {cov[1]:.0%} (< 100% means the edges are padded by repetition)")
            n += 1
            if res.valid:
                stats["inf"].append(res.inference_ms)
                stats["pre"].append(res.preprocess_ms)
                stats["h"].append(res.model_height_m)
                stats["v"].append(float(res.pose_v[0]))
                if res.calib_obs_rpy_deg is not None:
                    stats["cal"].append(res.calib_obs_rpy_deg)
            if log_f:
                log_f.write(json.dumps({"t": round(t, 3), **summarize(res)}) + "\n")

            need_img = args.out or args.show or args.save_frames
            if not need_img:
                continue
            img = frame.bgr().copy()
            drv.draw(img, res, path_style=args.path_style, show_views=show_views, show_horizon=show_views,
                     hud_extra=[f"t {t:6.2f}s  hfov {drv.cam.hfov_deg:.1f} pitch {drv.cam.pitch_deg:+.2f} "
                                f"yaw {drv.cam.yaw_deg:+.2f} h {drv.cam.height_m:.2f}"])
            if args.out_scale != 1.0:
                img = cv2.resize(img, None, fx=args.out_scale, fy=args.out_scale, interpolation=cv2.INTER_AREA)
            if args.out:
                if writer is None:
                    writer = open_writer(args.out, img.shape[1], img.shape[0])
                writer.write(img)
            if args.save_frames:
                due = False
                while save_at and t >= save_at[0] - DT / 2:
                    save_at.pop(0)
                    due = True
                if next_save is not None and t >= next_save:
                    next_save += args.save_every
                    due = True
                if due:
                    args.save_frames.mkdir(parents=True, exist_ok=True)
                    stem = f"{(args.video.stem if args.video else 'shm')}_{t:07.2f}s"
                    cv2.imwrite(str(args.save_frames / f"{stem}.png"), img)
                    if args.save_inputs:
                        cv2.imwrite(str(args.save_frames / f"{stem}_model_input.png"),
                                    draw_model_inputs(drv.packer.pack(frame)))
                    print(f"saved {stem}.png  curv {res.desired_curvature:+.4f}/m  v {res.v_ego * 3.6:.1f} km/h"
                          f" ({res.v_ego_source})")
            if args.show:
                cv2.imshow("openpilot", img)
                key = cv2.waitKey(0 if paused else 1) & 0xFF
                cam = drv.cam
                step_keys = {
                    ord("w"): dict(pitch_deg=cam.pitch_deg + 0.25), ord("s"): dict(pitch_deg=cam.pitch_deg - 0.25),
                    ord("a"): dict(yaw_deg=cam.yaw_deg + 0.25), ord("d"): dict(yaw_deg=cam.yaw_deg - 0.25),
                    ord("="): dict(height_m=cam.height_m + 0.05), ord("-"): dict(height_m=cam.height_m - 0.05),
                }
                if key == ord("q"):
                    break
                elif key == ord(" "):
                    paused = not paused
                elif key in step_keys:
                    drv.set_camera(cam.replace(**step_keys[key]))
                elif key in (ord("["), ord("]")):
                    hf = cam.hfov_deg + (1.0 if key == ord("]") else -1.0)
                    drv.set_camera(CameraModel.from_hfov(cam.width, cam.height, hf, height_m=cam.height_m,
                                                         roll_deg=cam.roll_deg, pitch_deg=cam.pitch_deg,
                                                         yaw_deg=cam.yaw_deg, name=cam.name))
                elif key == ord("v"):
                    show_views = not show_views
                elif key == ord("r"):
                    drv.reset()
                elif key == ord("p"):
                    print(json.dumps(drv.cam.to_dict()))
    except KeyboardInterrupt:
        pass
    finally:
        if writer is not None:
            writer.release()
        if log_f:
            log_f.close()
        if args.show:
            cv2.destroyAllWindows()

    el = time.perf_counter() - t_start
    print(f"\n{n} steps, {el:.1f} s ({n / max(el, 1e-9):.1f} steps/s)")
    if stats["inf"]:
        print(f"median inference {np.median(stats['inf']):.2f} ms, median preprocessing {np.median(stats['pre']):.2f} ms")
        print(f"median model-estimated camera height {np.median(stats['h']):.2f} m (use it for --height so the path sits on the road)")
        print(f"model-estimated speed: median {np.median(stats['v']) * 3.6:.1f} km/h, max {np.max(stats['v']) * 3.6:.1f} km/h")
    if args.v_ego and args.v_ego > 3 and stats["v"] and drv is not None:
        # the model's sense of speed is proportional to the assumed focal length (FOV too large → image shrunk → motion looks slower)
        ratio = float(np.median(stats["v"])) / args.v_ego
        f_new = drv.cam.fx / ratio
        hf_new = math.degrees(2 * math.atan(drv.cam.width / 2 / f_new))
        print(f"model speed / known speed = {ratio:.2f} → suggest --hfov {hf_new:.1f} (now {drv.cam.hfov_deg:.1f}; "
              f"focal length f_new = f / ratio; run again afterwards to confirm the ratio ≈ 1)")
    if len(stats["cal"]) >= 20 and drv is not None:
        cal = np.median(np.array(stats["cal"]), axis=0)
        print(f"suggested from pose (straight, > 24 km/h, {len(stats['cal'])} steps): --pitch {cal[1]:.2f} --yaw {cal[2]:.2f}"
              f" (now {drv.cam.pitch_deg:.2f} / {drv.cam.yaw_deg:.2f})")
    if args.out:
        print(f"output: {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
