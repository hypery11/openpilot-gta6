#!/usr/bin/env python3
"""在影片或即時共享記憶體影格上跑 openpilot 駕駛模型，輸出 / 顯示 comma 風格疊圖。

影片（以時間戳重新取樣成 20 Hz；有 ffmpeg 時直接解成 NV12，YUV 不經 RGB 來回轉）：

    uv run tools/op_overlay.py clip.mp4 --hfov 70 --height 1.3 --pitch 2 --out logs/op.mp4
    uv run tools/op_overlay.py fcamera.hevc --cam comma-os04c10 --pitch -1.69 --yaw -0.37 \\
        --save-frames logs/openpilot_samples --save-at 12,25,57

即時（rpbridge 或 opgta6.sim 寫入的 /rpb_frames）：

    uv run tools/op_overlay.py --shm rpb_frames --show --hfov 70 --pitch 3

--show 視窗按鍵：q 離開、空白 暫停、w/s pitch ±0.25°、a/d yaw ±0.25°、[/] HFOV ±1°、
-/= 高度 ±0.05 m、v 顯示模型取景框與地平線、r 重設遞迴狀態、p 印出目前相機參數。

結束時會印出：推論時間、模型估的相機高度、依位姿算出的建議 pitch / yaw（同 openpilot calibrationd）。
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

DT = 0.05  # 模型 20 Hz
PRESETS = ("hfov", "comma-os04c10", "comma-ar0231", "gta-chase", "gta-hood")


# ---------------------------------------------------------------------------
# 影片來源
# ---------------------------------------------------------------------------
def probe(path: Path) -> tuple[int, int, float | None]:
    """(寬, 高, fps)；裸 .hevc 串流沒有時間資訊 → fps None。"""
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
    """依序產生 (時間秒, Frame)。ffmpeg → NV12（原始 YUV）；cv2 → BGR。"""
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
    """每個 50 ms 區間只取第一張（來源 20/40/60 fps 時剛好等間隔；30 fps 會有 ±17 ms 抖動）。"""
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
        raise SystemExit(f"找不到共享記憶體 /{name}（rpbridge 或 opgta6.sim 有在跑嗎？）")
    print(f"shm /{name}: source={r.source} {r.max_w}x{r.max_h}")
    t0 = None
    try:
        while True:
            f = r.wait(timeout_s=0.5)
            if f is None:
                if not r.writer_alive():
                    print("writer 已停止")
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
    raise RuntimeError(f"無法建立輸出影片 {path}")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("video", nargs="?", type=Path, help="影片檔（mp4 / mkv / hevc …）")
    ap.add_argument("--shm", help="改讀即時共享記憶體影格環（例如 rpb_frames）")
    ap.add_argument("--cmd-port", type=int, help="（ARCHITECTURE 共通參數；這個工具不送指令，忽略）")
    ap.add_argument("--telem-port", type=int, help="（ARCHITECTURE 共通參數；這個工具不收遙測，忽略）")
    ap.add_argument("--model", type=Path, default=DEFAULT_MODEL_PATH)
    ap.add_argument("--backend", default="ort-cpu", choices=BACKENDS)
    ap.add_argument("--cam", default="hfov", choices=PRESETS, help="相機預設（hfov = 只用 --hfov）")
    ap.add_argument("--hfov", type=float, help="來源畫面水平 FOV（度），預設 70")
    ap.add_argument("--height", type=float, help="相機離地高度 m（畫路徑用），預設 1.22")
    ap.add_argument("--pitch", type=float, help="俯角（度，+ = 往下看）")
    ap.add_argument("--yaw", type=float, help="偏航（度，+ = 鏡頭往左，消失點在中心右邊）")
    ap.add_argument("--roll", type=float, help="滾轉（度）")
    ap.add_argument("--latency", type=float, default=0.2, help="擷取 → 遊戲反應總延遲 s（action_t）")
    ap.add_argument("--v-ego", type=float, help="已知的固定車速 m/s（換算曲率用；結束時也會用它建議 --hfov）")
    ap.add_argument("--v-source", default="pose", choices=("pose", "plan"))
    ap.add_argument("--src-fps", type=float, help="來源 fps（裸 .hevc 預設 20）")
    ap.add_argument("--decoder", default="auto", choices=("auto", "ffmpeg", "cv2"))
    ap.add_argument("--start", type=float, default=0.0, help="從第幾秒開始")
    ap.add_argument("--duration", type=float, help="最多處理幾秒")
    ap.add_argument("--out", type=Path, help="輸出疊圖影片（20 fps）")
    ap.add_argument("--out-scale", type=float, default=1.0, help="輸出影片縮放")
    ap.add_argument("--show", action="store_true", help="開視窗即時顯示（可用按鍵調參數）")
    ap.add_argument("--views", action="store_true", help="畫出模型 narrow / wide 取景框與地平線")
    ap.add_argument("--path-style", default="accel", choices=("accel", "stock"))
    ap.add_argument("--save-frames", type=Path, help="另存疊圖 PNG 的資料夾")
    ap.add_argument("--save-at", help="要另存的時間點（秒，逗號分隔）")
    ap.add_argument("--save-every", type=float, help="每隔幾秒另存一張")
    ap.add_argument("--save-inputs", action="store_true", help="另存時也存模型實際看到的兩個視角")
    ap.add_argument("--log", type=Path, help="每步摘要寫成 JSONL")
    args = ap.parse_args(argv)

    if (args.video is None) == (args.shm is None):
        ap.error("要給影片檔或 --shm（二選一）")

    if args.video is not None:
        w, h, fps = probe(args.video)
        fps = args.src_fps or fps or 20.0
        frames = resample_20hz(iter_video(args.video, fps, args.start, args.decoder))
        print(f"{args.video.name}: {w}x{h} @ {fps:.2f} fps → 20 Hz")
    else:
        frames = resample_20hz(iter_shm(args.shm))  # rpbridge 可能是 60 fps：每 50 ms 取最新一張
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
                    print(f"暖機 {drv.warmup():.1f} s（編譯 / JIT）")
                print(f"model: sha256 {drv.model_info.get('sha256', '?')[:12]}…  backend {drv.runner.name}")
            res = drv.step(frame, v_ego=args.v_ego, t_ns=int(t * 1e9) if args.video is not None else None)
            if n == 0:
                cov = drv.packer.coverage
                print(f"model view coverage: narrow {cov[0]:.0%}  wide {cov[1]:.0%}（< 100% 代表邊緣被重複填補）")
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
                          f"（{res.v_ego_source}）")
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
    print(f"\n{n} 步，{el:.1f} s（{n / max(el, 1e-9):.1f} 步/秒）")
    if stats["inf"]:
        print(f"推論中位數 {np.median(stats['inf']):.2f} ms，前處理中位數 {np.median(stats['pre']):.2f} ms")
        print(f"模型估計相機高度中位數 {np.median(stats['h']):.2f} m（--height 用它，路徑才會貼在路面上）")
        print(f"模型估計速度：中位數 {np.median(stats['v']) * 3.6:.1f} km/h，最大 {np.max(stats['v']) * 3.6:.1f} km/h")
    if args.v_ego and args.v_ego > 3 and stats["v"] and drv is not None:
        # 模型的速度感知與假設的焦距成正比（FOV 設太大 → 畫面被縮小 → 移動看起來變慢）
        ratio = float(np.median(stats["v"])) / args.v_ego
        f_new = drv.cam.fx / ratio
        hf_new = math.degrees(2 * math.atan(drv.cam.width / 2 / f_new))
        print(f"模型速度 / 已知速度 = {ratio:.2f} → 建議 --hfov {hf_new:.1f}（目前 {drv.cam.hfov_deg:.1f}；"
              f"焦距 f_new = f / 比值，改完再跑一次確認比值≈1）")
    if len(stats["cal"]) >= 20 and drv is not None:
        cal = np.median(np.array(stats["cal"]), axis=0)
        print(f"依位姿（直線、> 24 km/h，{len(stats['cal'])} 步）建議：--pitch {cal[1]:.2f} --yaw {cal[2]:.2f}"
              f"（目前 {drv.cam.pitch_deg:.2f} / {drv.cam.yaw_deg:.2f}）")
    if args.out:
        print(f"輸出：{args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
