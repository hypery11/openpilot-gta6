"""openpilot-gta6 main program: video -> perception (20 Hz) -> Plan -> control thread (60 Hz) -> rpbridge -> PS5.

  uv run python -m opgta6.app.drive                       # Remote Play (start rpbridge first)
  uv run python -m opgta6.app.drive --source sim          # simulator (start uv run python -m opgta6.sim first)
  uv run python -m opgta6.app.drive --source camera       # camera (rpbridge --no-video handles control)
  uv run python -m opgta6.app.drive --source video --video logs/xxx/frames.mkv   # offline perception review
Keys (video window):
  Space  engage/disengage autopilot   X  emergency stop (disengage + 1 s ESTOP)   Q/Esc  quit
  R      start/stop recording         +/-  cruise speed +/-5 km/h                 L  cycle lateral source
  O      openpilot shadow/steering    V  camera mode: switch view (raw/rectified)  D  black window (camera mode, anti-glare)
"""

from __future__ import annotations

import argparse
import sys
import time
import tomllib

import cv2
import numpy as np

from ..ipc.udp import CommandSender, TelemetryReceiver
from ..sources.remoteplay import ShmSource
from ..plan import Plan
from ..types import Frame
from .config import AppConfig, load_config, resolve
from .controlloop import ControlLoop
from .perception import PerceptionPipeline
from .recorder import Recorder
from .ui import MjpegServer, _text, draw_hud

LATERAL_SOURCES = ["auto", "openpilot", "lanes", "minimap"]


def parse_overrides(items: list[str]) -> dict:
    """--set lateral.t_lookahead_s=1.0 -> {"lateral": {"t_lookahead_s": 1.0}} (values parsed as TOML)."""
    out: dict = {}
    for it in items:
        key, _, val = it.partition("=")
        try:
            v = tomllib.loads(f"v = {val}")["v"]
        except tomllib.TOMLDecodeError:
            v = val
        d = out
        parts = key.strip().split(".")
        for p in parts[:-1]:
            d = d.setdefault(p, {})
        d[parts[-1]] = v
    return out


class CameraPipeline:
    """Camera mode: raw camera frame -> ScreenRectifier (ArUco) -> rectified "screen" frame.

    The calibration file (configs/screen_calib.json) comes from tools/camera_preview.py; without one, markers are searched live and locked automatically.
    """

    def __init__(self, cfg: AppConfig) -> None:
        from ..sources.camera import CameraSource
        from ..vision.rectify import RectifiedSource, ScreenRectifier

        sc = cfg.source
        dev = int(sc.camera) if sc.camera.isdigit() else sc.camera
        cam = CameraSource(dev, width=sc.camera_width, height=sc.camera_height, fps=sc.camera_fps)
        p = resolve(sc.rectify_config)
        if p.exists():
            rect = ScreenRectifier.load(p)
            print(f"[camera] loaded screen calibration {p}")
        else:
            rect = ScreenRectifier()
            print(f"[camera] no {p}: detecting ArUco markers live (better: calibrate with tools/camera_preview.py first and press s to save)")
        self.src = RectifiedSource(cam, rect)
        self.rect = rect
        self.name = "camera"

    @property
    def last_raw(self) -> Frame | None:
        return self.src.last_raw

    def start(self) -> None:
        self.src.start()

    def read(self, timeout_s: float = 0.1) -> Frame | None:
        return self.src.read(timeout_s)

    def setup_view(self) -> np.ndarray | None:
        """View for the UI before locking: raw camera + marker detection status."""
        if self.src.last_raw is None:
            return None
        return self.rect.draw(self.src.last_raw.bgr().copy(), self.src.last_result)

    def stop(self) -> None:
        self.src.stop()


def build_source(cfg: AppConfig):
    kind = cfg.source.kind
    if kind in ("remoteplay", "sim"):
        return ShmSource(cfg.bridge.shm, name=kind)
    if kind == "camera":
        return CameraPipeline(cfg)
    if kind == "video":
        from ..sources.video import VideoFileSource

        return VideoFileSource(str(resolve(cfg.source.video)), loop=cfg.source.video_loop)
    raise ValueError(f"unknown video source {kind}")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", action="append", default=None,
                    help="config file layered on default.toml; repeatable, applied in order (e.g. --config configs/local.toml --config configs/gta6_highway.toml)")
    ap.add_argument("--source", choices=["remoteplay", "sim", "camera", "video"])
    ap.add_argument("--video", help="video path for --source video")
    ap.add_argument("--record", action="store_true", help="start recording immediately")
    ap.add_argument("--no-window", action="store_true")
    ap.add_argument("--web-port", type=int)
    ap.add_argument("--auto-engage", action="store_true", help="engage automatically once perception and bridge are ready (for simulator tests; do not use on the real game)")
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE", help="override a setting, e.g. --set lateral.t_lookahead_s=1.0")
    args = ap.parse_args(argv)

    ov = parse_overrides(args.set)
    if args.source:
        ov.setdefault("source", {})["kind"] = args.source
    if args.video:
        ov.setdefault("source", {})["video"] = args.video
    if args.no_window:
        ov.setdefault("ui", {})["window"] = False
    if args.web_port is not None:
        ov.setdefault("ui", {})["web_port"] = args.web_port
    cfg = load_config(args.config, ov)

    source = build_source(cfg)
    source.start()
    perception = PerceptionPipeline(cfg)
    for msg in perception.status_lines():
        print(f"[perception] {msg}")
    sender = CommandSender(cfg.bridge.host, cfg.bridge.cmd_port, claim="drive")
    telem = TelemetryReceiver(cfg.bridge.host, cfg.bridge.telem_port, takeover=True).start()
    recorder: Recorder | None = None

    def start_recording() -> Recorder:
        r = Recorder(resolve(cfg.record.dir), cfg.record.fourcc, cfg.record.video)
        print(f"[record] recording to {r.dir}")
        return r

    if args.record:
        recorder = start_recording()
    ctl = ControlLoop(cfg, sender, telem, logger=recorder)
    ctl.start()
    web = None
    if cfg.ui.web_port:
        try:
            web = MjpegServer(cfg.ui.web_port, cfg.ui.web_fps).start()
            print(f"[ui] live view: http://<this Mac's IP>:{cfg.ui.web_port}/")
        except OSError as e:
            print(f"[ui] cannot start web server (port {cfg.ui.web_port}): {e}")

    period = 1.0 / cfg.perception.rate_hz
    next_t = time.monotonic()
    fps_ema, last_proc = 0.0, time.monotonic()
    view_camera = False
    dark = cfg.ui.dark_window
    last_engage_try = 0.0
    t_invalid0: float | None = None
    last_wake = 0.0
    last_print = 0.0
    win = "openpilot-gta6"
    try:
        while True:
            # Take the "latest" frame on a rate_hz beat (the openpilot model needs a steady 20 Hz)
            now = time.monotonic()
            if now < next_t:
                time.sleep(next_t - now)
            next_t = max(next_t + period, time.monotonic() - period)
            frame = source.read(timeout_s=period)
            if frame is None:
                blank = source.setup_view() if isinstance(source, CameraPipeline) else None
                if blank is None:
                    blank = np.zeros((360, 640, 3), np.uint8)
                    _text(blank, "Waiting for frames... (is rpbridge / sim / camera running?)", (20, 180), 0.7)
                else:
                    _text(blank, "Camera mode: waiting for screen calibration (4 ArUco markers)", (20, 60), 0.8)
                draw_hud(blank, ctl.status, 0.0)
                if cfg.ui.window:
                    cv2.imshow(win, blank)
                    if _handle_key(cv2.waitKey(1) & 0xFF, ctl, cfg, perception) == "quit":
                        break
                continue
            plan: Plan = perception.process(frame, ctl.status)
            ctl.set_plan(plan)
            if time.monotonic() - last_print > 2.0:  # print even with a window (handy for remote monitoring)
                last_print = time.monotonic()
                st = ctl.status
                print(f"[status] {st.state.value:13s} src={plan.debug.get('lat_source', 'none'):9s} "
                      f"v_est={'--' if st.v_est is None else f'{st.v_est:5.2f}'} v_tgt={st.v_target:5.2f}({st.limiter}) "
                      f"steer={st.steer:+.3f} thr={st.throttle:.2f} brk={st.brake:.2f} k={st.k_cmd * 1e3:+.2f}e-3 "
                      f"age={st.frame_age_ms:.0f}ms {perception.hud_lines(plan)[0]}", flush=True)
            # Auto-engage mode: perception stays invalid (GTA's idle cinematic camera hides the HUD -> no minimap -> can't engage -> no input sent -> never leaves it)
            if plan.debug.get("on_foot"):
                t_invalid0 = None  # player not in a vehicle: don't wake, don't engage (HUD shows Not in a vehicle)
            elif plan.debug.get("cinematic") and args.auto_engage and time.monotonic() - last_wake > 3.0:
                last_wake = time.monotonic()
                ctl.wake(0.25)  # cinematic camera: nudge the left stick to exit (no buttons)
            elif args.auto_engage and cfg.idle_wake_s > 0 and ctl.status.state.value == "disabled" and not plan.valid:
                if t_invalid0 is None:
                    t_invalid0 = time.monotonic()
                elif time.monotonic() - t_invalid0 > cfg.idle_wake_s and time.monotonic() - last_wake > cfg.idle_wake_s:
                    last_wake = time.monotonic()
                    ctl.wake(0.25)
                    print("[wake] perception still invalid (game may be in idle cinematic camera) -> nudging left stick", flush=True)
            else:
                t_invalid0 = None
            if args.auto_engage and not plan.debug.get("on_foot") and ctl.status.state.value == "disabled" \
                    and time.monotonic() - last_engage_try > 1.0:
                last_engage_try = time.monotonic()
                ctl.eng.request_engage()
            t = time.monotonic()
            fps_ema = 0.9 * fps_ema + 0.1 / max(t - last_proc, 1e-3)
            last_proc = t
            if recorder is not None:
                recorder.log_frame(frame.bgr(), frame.seq, frame.t_capture_ns)
                recorder.log_plan(perception.summary(plan))
            # Display
            if view_camera and isinstance(source, CameraPipeline) and source.last_raw is not None:
                view = perception.draw_on_camera(source.last_raw.bgr().copy(), plan, source.rect)
            else:
                view = perception.draw(frame.bgr().copy(), plan)
            draw_hud(view, ctl.status, fps_ema, perception.hud_lines(plan) + (["REC"] if recorder else []))
            if web is not None:
                web.publish(view, {"state": ctl.status.state.value, "v_est": ctl.status.v_est,
                                   "steer": ctl.status.steer, "alerts": ctl.status.alerts})
            if cfg.ui.window:
                show = np.zeros((90, 160, 3), np.uint8) if dark else cv2.resize(view, None, fx=cfg.ui.scale, fy=cfg.ui.scale)
                cv2.imshow(win, show)
                act = _handle_key(cv2.waitKey(1) & 0xFF, ctl, cfg, perception)
                if act == "quit":
                    break
                if act == "record":
                    if recorder is None:
                        recorder = start_recording()
                        ctl.logger = recorder
                    else:
                        ctl.logger = None
                        recorder.close()
                        print(f"[record] saved to {recorder.dir} ({recorder.dropped} dropped)")
                        recorder = None
                elif act == "view":
                    view_camera = not view_camera
                elif act == "dark":
                    dark = not dark
    except KeyboardInterrupt:
        pass
    finally:
        # During shutdown ignore repeated Ctrl-C/SIGINT (uv run forwarding + the process group each send one): a second interrupt would cut off recording finalization and the mp4 would have no index
        import signal as _signal

        _signal.signal(_signal.SIGINT, _signal.SIG_IGN)
        ctl.stop()
        ctl.join(timeout=1.0)
        telem.stop()
        source.stop()
        if recorder is not None:
            recorder.close()
            print(f"[record] saved to {recorder.dir}")
        if web is not None:
            web.stop()
        cv2.destroyAllWindows()


def _handle_key(key: int, ctl: ControlLoop, cfg: AppConfig, perception: PerceptionPipeline) -> str | None:
    if key == 255:
        return None
    if key in (ord("q"), 27):
        return "quit"
    if key == ord(" "):
        ctl.toggle_engage()
    elif key == ord("x"):
        ctl.estop()
    elif key == ord("r"):
        return "record"
    elif key in (ord("+"), ord("=")):
        cfg.longitudinal.v_cruise = min(cfg.longitudinal.v_max, cfg.longitudinal.v_cruise + 5 / 3.6)
        print(f"cruise {cfg.longitudinal.v_cruise * 3.6:.0f} km/h")
    elif key == ord("-"):
        cfg.longitudinal.v_cruise = max(5 / 3.6, cfg.longitudinal.v_cruise - 5 / 3.6)
        print(f"cruise {cfg.longitudinal.v_cruise * 3.6:.0f} km/h")
    elif key == ord("l"):
        i = LATERAL_SOURCES.index(cfg.perception.lateral_source) if cfg.perception.lateral_source in LATERAL_SOURCES else 0
        cfg.perception.lateral_source = LATERAL_SOURCES[(i + 1) % len(LATERAL_SOURCES)]
        print(f"lateral source: {cfg.perception.lateral_source}")
    elif key == ord("o"):
        cfg.perception.openpilot_shadow = not cfg.perception.openpilot_shadow
        ctl.use_model_curvature = False  # curvature passthrough only turned on manually after verification; default is path + pure pursuit
        print(f"openpilot {'shadow mode' if cfg.perception.openpilot_shadow else 'steering'}")
    elif key == ord("v"):
        return "view"
    elif key == ord("d"):
        return "dark"
    return None


if __name__ == "__main__":
    main(sys.argv[1:])
