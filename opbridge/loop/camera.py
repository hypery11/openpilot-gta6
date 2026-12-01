"""Camera thread: game frame → virtual camera → VisionIPC; optical flow (speed, yaw rate) runs on the same frame.

Part of GTA6Bridge split out of opbridge/run.py: self is the GTA6Bridge; all state is created in GTA6Bridge.__init__.
"""

from __future__ import annotations

import queue
import time
import cv2
import numpy as np
from opbridge.hud import view_thumbnail
from opbridge.navinstr import arrow_heading_luma
from opbridge.frames import SendPacer
from opbridge.state import (accel_bounds)
from opbridge.sources import letterbox


class CameraMixin:
    # ---------------------------------------------------------------- camera thread
    def camera_loop(self) -> None:
        # at least 48 ms between frames, no catch-up (see
        # frames.SendPacer: bursts make modeld skip frame ids → commIssue)
        pacer = SendPacer(0.048)
        lb_n = 0
        while not self.exit.is_set():
            got = self.frames.get(timeout_s=0.045)
            if got is None:
                if self.frames.done:
                    print("[opbridge] replay finished")
                    self.exit.set()
                    break
                self.stats["cam_miss"] += 1
                continue
            nv12, t_src, meta = got
            if self.profile.vcam is not None:
                # Virtual camera gap fill: ego motion from the previous frame to this
                # one (latest speed and yaw rate from the main loop, left positive)
                if self.rec_phase:
                    # in recovery (R3 held so the camera faces back, reversing): no history, clean pre-fill when it ends
                    self.packer.reset_fill()
                motion = None
                if self.vc_last_t is not None and self.vc_vy is not None:
                    dt = min(0.2, max(0.0, t_src - self.vc_last_t))
                    motion = (self.vc_vy[0] * dt, self.vc_vy[1] * dt)
                self.vc_last_t = t_src
                tp = time.perf_counter()
                packed = self.packer.pack(nv12, motion, self._vcam_yaw(nv12), billboards=self._billboards())
                self.stats["pack_ms"] = (time.perf_counter() - tp) * 1000.0
                if self.frame_id % 4 == 0:  # 5 Hz: thumbnail of what openpilot sees, for tools/rp_view.py
                    try:
                        pk = self.packer
                        self.view_tx.send(view_thumbnail(pk.y[:pk.dst_h, :pk.dst_w], pk.uv[:pk.dst_h // 2, :pk.dst_w],
                                                         pk.model_crops))
                    except Exception:  # noqa: BLE001  display only; failure does not affect driving
                        pass
            else:
                packed = self.packer.pack(nv12)
            # wait only right before sending: interval = max(48 ms, per-frame processing time)
            wait = pacer.wait_s(time.monotonic())
            if wait > 0:
                time.sleep(wait)
            self.stats["send_gap_ms"] = pacer.sent(time.monotonic()) * 1000.0
            self.sensors.camerad.cam_send_yuv_road(packed)
            self.frame_id = self.sensors.camerad.frame_road_id
            self.stats["frames"] += 1

            y = nv12[:1080]
            lb_n = lb_n + 1 if letterbox(y) else 0
            self.stats["letterbox"] = lb_n
            if meta is not None and "v" in meta:
                v, r = meta["v"], meta["yaw"]  # replaying an opbridge recording: use the recorded motion (repeatable A/B)
            else:
                if self.flow_pitch_pending is not None:
                    self.cam = self.cam.replace(pitch_deg=self.flow_pitch_pending)
                    self.flow.set_camera(self.cam)
                    self.flow_pitch_pending = None
                t0 = time.perf_counter()
                res = self.flow.process(y, t_ns=int(t_src * 1e9))
                self.stats["flow_ms"] = (time.perf_counter() - t0) * 1000.0
                v = res.v_mps * self.speed_scale if res.valid and res.v_mps is not None else None
                r = res.yaw_rate_rps if res.valid else None
                if v is None and getattr(res, "duplicate", False):
                    v, r = 0.0, 0.0  # frame completely unchanged (no estimate yet) = car is stopped
            # "Are we moving" for stuck recovery: absolute optical-flow speed (when reversing with R3 held the camera
            # faces back, so the sign is unreliable; the speed filter clamps negatives to 0)
            if v is not None:
                self.v_abs += 0.3 * (abs(v) - self.v_abs)
            # Optical-flow outlier → replace with the model's camera odometry (with learned scale)
            self.v_flow_raw = v
            if meta is None and time.monotonic() - self.co_v_t < 0.3:
                v = self.speed_xc.check(v, self.co_v, self.co_vstd)
            if self.rec_phase:
                self.ego_hold_until = time.monotonic() + 2.0  # R3 reverse view faces back: what we see is the car's front
            ego_ok = (self.ego_finder is not None and v is not None and v >= self.ego_finder.cfg.v_min
                      and time.monotonic() > self.ego_hold_until)
            vq = self.vis_q  # set to None when the YOLO thread fails
            if vq is not None and self.frame_id % 2 == 0 and (self.aeb is not None or ego_ok):
                try:
                    vq.put_nowait((t_src, nv12, ego_ok))
                except queue.Full:
                    self.stats["vis_drop"] = self.stats.get("vis_drop", 0) + 1
            if self.minimap_cfg is not None and self.frame_id % 10 == 0:
                bgr = cv2.cvtColor(nv12, cv2.COLOR_YUV2BGR_NV12)
                try:
                    self.route_deg = self._route_angle(bgr, self.minimap_cfg)
                    self.route_t = time.monotonic()
                except Exception:  # noqa: BLE001
                    self.route_deg = None
            mode = self.args.record
            # drive: openpilot engaged or moving in a car (on foot or stopped: no recording)
            if self.rec_q is not None and (mode == "all" or (
                    mode == "drive" and (self.op_was_active or (abs(v or 0.0) > 1.0 and not self.on_foot))) or (
                    mode == "turns" and self.turn is not None and (self.turn.phase or self.lost_lane_latched))):
                try:
                    self.rec_q.put_nowait((self.frame_id, t_src, nv12, v, r))
                except queue.Full:
                    self.stats["rec_drop"] = self.stats.get("rec_drop", 0) + 1
            # Nav thread sample rate: 10 Hz when route following (the bridge drives itself), 5 Hz near an intersection
            # or stopped where there are no lanes, 2 Hz otherwise
            follow = self.turn is not None and self.turn.manual
            nav_fast = self.turn is not None and (self.turn.phase in ("approach", "turn") or self.lost_lane_latched)
            if self.odo_q is not None and self.frame_id % (2 if follow else 4 if nav_fast else 10) == (1 if follow else 3):
                try:
                    self.odo_q.put_nowait((time.monotonic(), nv12))
                except queue.Full:
                    pass
            with self.lock:
                # Driving ourselves (openpilot engaged, not in recovery) → use the sent
                # pedals to bound changes in the speed estimate (see state.accel_bounds)
                ab = accel_bounds(self.out[1], self.out[2]) if (self.driving and not self.rec_phase) else None
                self.motion.update(t_src, v, r, ab)
                if v is not None:
                    self.motion_wall_t = time.monotonic()
                    if self.calib is not None and not self.rec_phase:
                        self.calib.add_est(time.monotonic(), self.motion.m.v)

    def _vcam_yaw(self, nv12: np.ndarray) -> float:
        """How far to turn the virtual camera (degrees, right positive) = heading of the car relative to the chase
        camera (minimap arrow). In curves the camera lags the car (median 4°, p90 8–17°); uncompensated, the lane angle
        the model measures is ≈ 1.05 × this angle (2026-11-20). Read every other frame (about 2 ms), exponentially
        smoothed; when unreadable, over 25° (camera turned away, R3 looking back)
        or in recovery → ease back to 0 (no compensation; camera guard takes over)."""
        if self.args.vcam_yaw != "on" or self.rec_phase:
            self.vyaw = 0.0
            return 0.0
        if self.frame_id % 2 == 0:
            try:
                a = arrow_heading_luma(nv12[: nv12.shape[0] * 2 // 3])
            except Exception:  # noqa: BLE001
                a = None
            if a is None or abs(a) > 25.0:
                self.vyaw *= 0.7
            else:
                self.vyaw += 0.5 * (a - self.vyaw)
        return self.vyaw if abs(self.vyaw) >= 0.5 else 0.0

    def _billboards(self) -> list | None:
        """Upright vehicle planes for the virtual camera (--vcam-bb): vehicle boxes from the latest YOLO run (≤ 0.25 s)
        → planes standing at their ground-contact distance. Ground projection squashes the lead car into a road patch;
        recording A/B (tools/vcam_ab.py): the model's lead detection rate in queues 70% → 97%."""
        bd = self.bb_dets
        if self.args.vcam_bb != "on" or bd is None or time.monotonic() - bd[0] > 0.25 or self.rec_phase:
            return None
        try:
            return self.packer.billboard_boxes(bd[1], bd[2], self.packer.src.width, self.packer.src.height) or None
        except Exception:  # noqa: BLE001  if it cannot be drawn, keep the plain ground projection
            return None

    def _chase_view(self, now: float) -> bool:
        """Whether the frame is the chase camera with the player in the
        car and the camera behind it (always true in the simulator)."""
        if self.profile.sim:
            return True
        if self.on_foot or self._cam_misaligned(now, 10.0):
            return False
        # With AEB on, YOLO runs every 2 frames: no own car at the center for 2 s = menu, map, cutscene, riding a bus…
        return self.aeb is None or self.vis_q is None or now - self.ego_seen_t <= 2.0
