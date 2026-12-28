"""Real-time simulation main loop: the main thread runs physics + rendering + ground truth (+ preview window); the bridge thread runs commands / arbitration / telemetry / frame publishing.

Timeline (all time.monotonic_ns()):
- Physics steps at a fixed physics_hz (an integer multiple of the game frame rate); the controller value the game receives at time t
  = the bridge output at t - input_delay (DelayLine).
- The game renders one frame every 1/game_fps seconds (from the state at that moment) into a queue; it may be published after t + pipeline_delay.
- The bridge publishes the "latest publishable" frame at publish_fps (60 Hz) (30 fps game -> each frame published twice);
  the slot's t_capture_ns = publish time (same as the real bridge), t_source_ns = state time when the game rendered it (simulator only),
  frame_index = stream frame count.
- Ground truth is one JSON line (UDP) per physics tick, t_ns = that state's time; the rendered tick carries game_frame,
  and its t_ns equals the frame's t_source_ns, so they align directly.
"""

from __future__ import annotations

import contextlib
import json
import math
import signal
import socket
import sys
import threading
import time
from collections import deque

import cv2
import numpy as np

from ..ipc.shm import FrameRingWriter
from ..ipc.stopflag import StopFlag
from ..ipc.udp import CommandReceiver, TelemetrySender
from ..types import bgr_to_nv12
from .bridge import BridgeConfig, DelayLine, FakeBridge, FrameQueue, QueuedFrame
from .config import SimConfig
from .course import Course
from .human import KeyboardHuman, NoHuman
from .render import Renderer, RenderParams
from .world import RunStats, SimWorld, WorldConfig

WINDOW = "opgta6.sim"


class GtPublisher:
    """Ground truth: one UDP packet per tick, containing one line of JSON (newline-terminated)."""

    def __init__(self, host: str, port: int) -> None:
        self.addr = (host, port)
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sent = 0

    def send(self, gt: dict) -> None:
        try:
            self.sock.sendto((json.dumps(gt, separators=(",", ":")) + "\n").encode(), self.addr)
            self.sent += 1
        except OSError:
            pass

    def close(self) -> None:
        self.sock.close()


class RealtimeSim:
    def __init__(self, cfg: SimConfig, human=None, course: Course | None = None) -> None:
        self.cfg = cfg
        self.course = course or Course.default()
        vp = cfg.vehicle_params()
        self.world = SimWorld(
            self.course,
            vp,
            WorldConfig(
                seed=cfg.seed, npc_count=cfg.npc, start_s=cfg.start_s, start_lane=cfg.start_lane,
                start_speed=cfg.start_speed, camera=cfg.camera, auto_reset=cfg.auto_reset, blocks=tuple(cfg.blocks),
            ),
        )
        self.renderer = Renderer(self.course, cfg.width, cfg.height, cfg.camera, RenderParams(texture=cfg.texture), vp, seed=cfg.seed)
        bgr_to_nv12(self.renderer.render(self.world.render_view()))  # warm-up: the first frame is slow; don't drop frames in the loop
        if human is None:
            human = KeyboardHuman() if cfg.show else NoHuman()
        self.human = human
        self.delay = DelayLine()
        self.frames = FrameQueue()
        self.stats = RunStats()
        self.substeps = max(1, int(round(cfg.physics_hz / cfg.game_fps)))
        self.tick_hz = cfg.game_fps * self.substeps
        self.bridge: FakeBridge | None = None
        self.rendered = 0
        self.dropped = 0
        self.resyncs = 0
        self.render_ms: deque[float] = deque(maxlen=600)
        self._stop = StopFlag()
        self._shown: QueuedFrame | None = None
        self.summary: dict | None = None
        self.wall_s = 0.0
        self.gt_sent = 0
        self._reset_req = False
        self._sim_error: BaseException | None = None

    def stop(self) -> None:
        self._stop.set()

    # ------------------------------------------------------------------
    def run(self) -> dict:
        cfg = self.cfg
        with contextlib.ExitStack() as stack:
            # Bind the command port first: if another bridge / simulator is using it, fail here instead of unlinking their shared memory
            cmd_rx = CommandReceiver(cfg.host, cfg.cmd_port)
            stack.callback(cmd_rx.close)
            writer = FrameRingWriter(cfg.shm, max_w=cfg.width, max_h=cfg.height, source="sim")
            stack.callback(writer.close)
            telem_tx = TelemetrySender(cfg.host, cfg.telem_port)
            stack.callback(telem_tx.close)
            gt_tx = GtPublisher(cfg.gt_host, cfg.gt_port)
            stack.callback(gt_tx.close)
            bridge = FakeBridge(
                BridgeConfig(cfg.width, cfg.height, cfg.publish_fps, cfg.telem_hz, cfg.button_whitelist),
                writer, cmd_rx, telem_tx, self.human, self.delay, self.frames,
            )
            self.bridge = bridge
            if cfg.show:
                cv2.namedWindow(WINDOW, cv2.WINDOW_AUTOSIZE)
                stack.callback(cv2.destroyAllWindows)
            if not cfg.quiet:
                print(self._banner(), flush=True)
            # The bridge thread must be punctual: shorten the GIL switch interval (default 5 ms)
            old_switch = sys.getswitchinterval()
            sys.setswitchinterval(0.0005)
            stack.callback(sys.setswitchinterval, old_switch)
            bridge.start()
            stack.callback(bridge.stop)
            t_start = time.monotonic()
            try:
                if cfg.show:
                    # On macOS cv2.waitKey takes at least ~12 ms each call: the main thread only runs the window and keyboard; physics + rendering go to a background thread
                    th = threading.Thread(target=self._sim_thread, args=(gt_tx,), name="opgta6-sim-world", daemon=True)
                    th.start()
                    try:
                        self._gui_loop(th)
                    finally:
                        self._stop.set()
                        th.join(timeout=5.0)
                    if self._sim_error is not None:
                        raise RuntimeError("simulation thread error") from self._sim_error
                else:
                    self._main_loop(gt_tx)
            finally:
                self.wall_s = time.monotonic() - t_start
                self.gt_sent = gt_tx.sent
        self.summary = self._make_summary()
        return self.summary

    def _sim_thread(self, gt_tx: GtPublisher) -> None:
        try:
            self._main_loop(gt_tx)
        except BaseException as e:  # hand over to the main thread to re-raise
            self._sim_error = e
        finally:
            self._stop.set()

    def _gui_loop(self, sim_thread: threading.Thread) -> None:
        """Main thread: show the latest published frame, read the keyboard (human controller), handle R / Esc."""
        h = self.human
        while not self._stop.is_set() and sim_thread.is_alive():
            self._preview()
            key = cv2.waitKeyEx(1)
            if isinstance(h, KeyboardHuman):
                h.feed_key(key)
                h.update()
                if h.reset_request:
                    h.reset_request = False
                    self._reset_req = True
                if h.quit:
                    self.stop()
            elif key == 27:
                self.stop()

    def _banner(self) -> str:
        c = self.cfg
        return (
            f"opgta6.sim: {c.width}x{c.height} {c.camera} | shm /{c.shm} | cmd udp:{c.cmd_port} | telemetry udp:{c.telem_port} | "
            f"ground truth udp:{c.gt_port}\n"
            f"  game {c.game_fps:g} fps, publish {c.publish_fps:g} fps, physics {self.tick_hz:g} Hz | input delay {c.input_delay_ms:g} ms, "
            f"pipeline delay {c.pipeline_delay_ms:g} ms | course {self.course.length:.0f} m, NPC {c.npc}"
            + ("\n  preview window: W/S throttle/brake, A/D steer (arrow keys also work), R reset, Esc quit" if c.show else "")
        )

    def _main_loop(self, gt_tx: GtPublisher) -> None:
        cfg, world, bridge = self.cfg, self.world, self.bridge
        sub = self.substeps
        tick_hz = self.tick_hz
        dt = 1.0 / tick_hz
        in_delay = int(cfg.input_delay_ms * 1e6)
        pipe_delay = int(cfg.pipeline_delay_ms * 1e6)
        frame_ns = 1e9 / cfg.game_fps
        t0 = time.monotonic_ns() + 20_000_000
        tick = 0
        next_status = time.monotonic() + cfg.status_every_s
        while not self._stop.is_set():
            if bridge.error is not None:
                raise RuntimeError("bridge thread error") from bridge.error
            t_tick = t0 + int(round(tick * 1e9 / tick_hz))
            now = time.monotonic_ns()
            if now < t_tick:
                time.sleep(min((t_tick - now) / 1e9, 0.005))
                continue
            if self._reset_req:
                self._reset_req = False
                world.reset_ego(world.s, 0, 0.0)
            if now - t_tick > 500_000_000:  # process was paused or similar -> shift the timeline, don't frantically catch up
                t0 += now - t_tick
                self.resyncs += 1
                continue
            game_frame = None
            if tick % sub == 0:
                k = tick // sub
                if now - t_tick <= frame_ns:
                    t_r = time.perf_counter()
                    img = self.renderer.render(world.render_view())
                    nv12 = bgr_to_nv12(img)
                    self.render_ms.append((time.perf_counter() - t_r) * 1e3)
                    self.frames.put(QueuedFrame(t_tick + pipe_delay, t_tick, k, nv12, img.copy() if cfg.show else None))
                    self.rendered += 1
                    game_frame = k
                else:
                    self.dropped += 1
            st = bridge.state
            pad = self.delay.at(t_tick - in_delay)  # controller value the game receives during [t_tick, t_tick + dt)
            world.pad_eff = pad
            gt = world.ground_truth(t_tick, game_frame)
            gt["bridge"] = {"ap": st.ap_output, "override": st.human_active, "watchdog": st.watchdog, "estop": st.estop}
            gt_tx.send(gt)
            world.step_pad(dt, pad)
            self.stats.update(world, dt, st.ap_output)
            tick += 1
            if cfg.duration is not None and world.t >= cfg.duration - 1e-9:
                break
            if not cfg.quiet and time.monotonic() >= next_status:
                next_status += cfg.status_every_s
                print(self._status_line(), flush=True)

    def _preview(self) -> None:
        f = self.bridge.last_published
        if f is None or f is self._shown or f.bgr is None:
            return
        self._shown = f
        img = f.bgr
        w = self.world
        st = self.bridge.state
        mode = "ESTOP" if st.estop else "AUTOPILOT" if st.ap_output else "HUMAN" if st.human_active else "WATCHDOG" if st.watchdog else "NEUTRAL"
        es = w.ego.s
        hp = self.human.pad()
        lines = [
            f"{mode}  v {es.v * 3.6:5.1f} km/h  e_lat {w.lat_offset:+.2f} m  e_psi {math.degrees(w.heading_err):+.1f} deg  gear {'D' if es.gear > 0 else 'R'}",
            f"out lx {st.output.lx:+6d} r2 {st.output.r2:3d} l2 {st.output.l2:3d} | human lx {hp.lx:+6d} r2 {hp.r2:3d} l2 {hp.l2:3d}"
            + (f" | render {np.median(self.render_ms):.1f} ms" if self.render_ms else ""),
        ]
        for i, t in enumerate(lines):
            cv2.putText(img, t, (12, 26 + 24 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 3, cv2.LINE_AA)
            cv2.putText(img, t, (12, 26 + 24 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
        s = self.cfg.show_scale
        if s != 1.0:
            img = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
        cv2.imshow(WINDOW, img)

    def _status_line(self) -> str:
        w = self.world
        b = self.bridge
        st = b.state
        rm = f"{np.median(self.render_ms):.1f}" if self.render_ms else "—"
        fps = self.rendered / max(w.t, 1e-6)
        return (
            f"[sim {w.t:7.1f}s] v {w.ego.s.v:5.1f} m/s  e_lat {w.lat_offset:+.2f} m  s {w.s:7.1f} m lap {w.lap}  "
            f"{'AP' if st.ap_output else 'HUMAN' if st.human_active else 'WD' if st.watchdog else '--'}  "
            f"game {fps:4.1f} fps  pub {b.frames_published} frames  render {rm} ms  cmds {b.cmd_count}"
        )

    def _make_summary(self) -> dict:
        s = self.stats.summary()
        b = self.bridge
        rm = np.array(self.render_ms) if self.render_ms else np.array([np.nan])
        sim_t = self.world.t
        s.update(
            {
                "frames_rendered": self.rendered,
                "frames_dropped": self.dropped,
                "frames_published": b.frames_published if b else 0,
                "game_fps": round(self.rendered / sim_t, 2) if sim_t > 0 else 0.0,
                "publish_fps": round(b.frames_published / self.wall_s, 2) if b and self.wall_s > 0 else 0.0,
                "render_ms_median": round(float(np.nanmedian(rm)), 2),
                "render_ms_p95": round(float(np.nanpercentile(rm, 95)), 2),
                "commands": b.cmd_count if b else 0,
                "overrides": b.arbiter.override_events if b else 0,
                "watchdog_trips": b.arbiter.watchdog_trips if b else 0,
                "resyncs": self.resyncs,
                "gt_messages": self.gt_sent,
            }
        )
        return s

    def format_summary(self) -> str:
        s = self.summary or self._make_summary()
        extra = {
            "frames": f"render {s['frames_rendered']} ({s['game_fps']} fps, dropped {s['frames_dropped']})",
            "publish": f"{s['frames_published']} ({s['publish_fps']} fps)",
            "render+NV12": f"median {s['render_ms_median']} ms, p95 {s['render_ms_p95']} ms",
            "commands": s["commands"],
            "overrides": s["overrides"],
            "watchdog": s["watchdog_trips"],
        }
        return self.stats.format(extra)


def main(argv: list[str] | None = None) -> int:
    from .config import config_from_args

    cfg = config_from_args(argv)
    sim = RealtimeSim(cfg)

    def _sig(signum, frame):  # noqa: ARG001
        sim.stop()

    old = {s: signal.signal(s, _sig) for s in (signal.SIGINT, signal.SIGTERM)}
    try:
        sim.run()
    except KeyboardInterrupt:
        pass
    finally:
        for s, h in old.items():
            signal.signal(s, h)
    print(sim.format_summary(), flush=True)
    return 0
