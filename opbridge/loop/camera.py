"""Camera thread: game frame → virtual camera → VisionIPC; optical flow (speed, yaw rate) runs on the same frame.

Part of GTA6Bridge split out of opbridge/run.py: self is the GTA6Bridge; all state is created in GTA6Bridge.__init__.
"""

from __future__ import annotations

import queue
import time
from collections import deque
import cv2
import numpy as np
from opbridge.hud import view_thumbnail
from opbridge.navinstr import arrow_heading_luma, camera_turn
from opbridge.frames import EvenClock, PictureLead, SendPacer, picture_motion, sleep_until
from opbridge.state import accel_bounds, pedal_decel
from opbridge.sources import letterbox


class CameraMixin:
    # ---------------------------------------------------------------- camera thread
    def camera_loop(self) -> None:
        # one picture every 50 ms, the road in it moved to that moment (frames.EvenClock, PictureLead); [picture] even = false:
        # the newest picture at least 48 ms after the last one, as it is. Never a burst: modeld skips frame ids → commIssue
        cfg = self.settings["picture"]
        pacer, clock, lead = SendPacer(0.048), EvenClock(), PictureLead()
        work_ms: deque[float] = deque([12.0], maxlen=40)  # time to get and convert a picture
        lb_n = 0
        while not self.exit.is_set():
            if even := cfg.even:
                # start as late as possible: the picture is then as new as possible when it leaves
                now = time.monotonic()
                sleep_until(min(now + 0.05, clock.due(now) - 0.001 * min(35.0, max(work_ms) + 2.0)))
            t_work = time.perf_counter()
            got = self.frames.get(timeout_s=0.010 if even else 0.045)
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
                if self.rec_phase or self.map_start.waiting:
                    # in recovery (R3 held so the camera faces back, reversing): no history, clean pre-fill when it ends
                    self.packer.reset_fill()
                t_picture = getattr(self.frames, "picture_t", None)  # replays have none: their pictures are evenly spaced
                # the same picture once more: the road in it has not moved (t_src itself goes on, for the optical flow)
                t_road = t_picture if even and t_picture is not None else t_src
                scale = self.speed_scale / self.geo_k if even else 1.0
                motion = ahead = None
                if self.vc_last_t is not None:
                    motion = picture_motion(self.vc_vy, scale, min(0.2, max(0.0, t_road - self.vc_last_t)))
                self.vc_last_t = t_road
                if even and t_picture is not None:
                    s = lead.seconds(clock.due(time.monotonic()), t_picture)
                    self.stats["lead_ms"] = s * 1000.0
                    if not (self.rec_phase or self.map_start.waiting):  # camera facing back or a map: nothing to move
                        ahead = picture_motion(self.vc_vy, scale, s)
                tp = time.perf_counter()
                packed = self.packer.pack(nv12, motion, self._vcam_yaw(nv12), billboards=self._billboards(), ahead=ahead)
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
            work_ms.append((time.perf_counter() - t_work) * 1000.0)
            # wait only right before sending: interval = max(48 ms, per-frame processing time)
            now = time.monotonic()
            wait = max(clock.due(now) - now if even else 0.0, pacer.wait_s(now))
            sleep_until(now + wait)
            now = time.monotonic()
            clock.sent(now)
            self.stats["send_gap_ms"] = pacer.sent(now) * 1000.0
            self.sensors.camerad.cam_send_yuv_road(packed)
            self.frame_id = self.sensors.camerad.frame_road_id
            self.stats["frames"] += 1

            y = nv12[:1080]
            if self.map_start.waiting:
                self._map_frame(nv12, t_src)
                continue
            lb_n = lb_n + 1 if letterbox(y) else 0
            self.stats["letterbox"] = lb_n
            if meta is not None and "v" in meta:
                v, r = meta["v"], meta["yaw"]  # replaying an opbridge recording: use the recorded motion (repeatable A/B)
            else:
                if self.flow_pitch_pending is not None:
                    self.cam = self.cam.replace(pitch_deg=self.flow_pitch_pending)
                    self.flow.set_camera(self.cam)
                    self.flow_pitch_pending = None
                if self._video_age(time.monotonic()) > self.sup.frozen_ease_s:
                    v = r = None  # stream stalled: the same old picture says nothing about the speed
                else:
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
                self.v_abs_t = time.monotonic()
            # Optical-flow outlier → replace with the model's camera odometry (with learned scale)
            self.v_flow_raw = v
            if self.calib is not None:
                self.calib.see_flow(v is not None)
            self.flow_doubt.see(time.monotonic(), v, self.motion.m.v)
            if meta is None:
                self.speed_xc.turning = (self.turn is not None and self.turn.manual and not self.rec_phase
                                         and time.monotonic() - self.co_v_t < 0.3)
                # near 0 under openpilot's throttle: taken as missing (D107); negative under throttle: missing, or the
                # odometry while the estimate is still low (D349, see SpeedCrossCheck.doubt)
                co_fresh = time.monotonic() - self.co_v_t < 0.3
                v = self.speed_xc.doubt(v, self.motion.speed.v, self.out[1], self.out[2],
                                        self.op_was_active and self.driving and not self.rec_phase,
                                        v_co=self.co_v if co_fresh else None, v_co_std=self.co_vstd if co_fresh else None)
                carried = self.speed_xc.carry_on(v, self.motion.speed.v, self.out[1], self.out[2], t_src - self.motion.m.t)
                if carried is not None and self.driving and not self.rec_phase:
                    v = carried  # almost no flow: the few values left are wrong
                elif time.monotonic() - self.co_v_t < 0.3:
                    v = self.speed_xc.check(v, self.co_v, self.co_vstd)
            if self.stands.on:
                v = 0.0  # braked to a standstill: a moving picture is somebody else's car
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
                t_prev = self.motion.m.t
                self.motion.update(t_src, v, r, ab)
                if v is not None:
                    self.motion_wall_t = time.monotonic()
                    v_est = self.motion.m.v
                    if self.route_guard is not None:
                        q = self.true_ratio.ratio  # the guard works in true speed, the car's estimate does not
                        fl = None if self.rec_phase else self.route_guard.floor(time.monotonic())
                        self.route_floor = None if fl is None else fl / q
                        v_est = self.motion.apply_floor(self.route_floor, t_src - t_prev if t_prev else 0.0)
                        # compared without its own correction
                        self.route_guard.add_est(time.monotonic(), v_est * q, pedal_decel(self.out[1], self.out[2]))
                        if not self.rec_phase:
                            now = time.monotonic()
                            self.true_ratio.add_est(now, self.v_flow_raw, self.flow_doubt.sure(now))
                    if self.calib is not None and not self.rec_phase:
                        self.calib.add_est(time.monotonic(), v_est)

    def _map_frame(self, nv12: np.ndarray, t_src: float) -> None:
        """--start-from-map: only openpilot gets the pictures of the map. For everything else the car stands still; no speed, route,
        calibration or recording from them. YOLO runs now and then so that it is loaded when the drive begins."""
        if self.frame_id % 2 == 0:
            try:
                self.map_view = arrow_heading_luma(nv12[: nv12.shape[0] * 2 // 3]) is not None
            except Exception:  # noqa: BLE001
                self.map_view = None
        with self.lock:
            self.motion.update(t_src, 0.0, 0.0, None)
            self.motion_wall_t = time.monotonic()
        if self.vis_q is not None and self.frame_id % 20 == 0:
            try:
                self.vis_q.put_nowait((t_src, nv12, False))
            except queue.Full:
                pass

    def _vcam_yaw(self, nv12: np.ndarray) -> float:
        """How far to turn the virtual camera (degrees, right positive): in tight curves the chase camera lags the car,
        the minimap arrow shows by how much. Small arrow angles are mostly wrong, so only a share of them is used
        (navinstr.camera_turn). Read every other frame (about 2 ms), exponentially smoothed; when unreadable, over 25°
        (camera turned away, R3 looking back) or in recovery → ease back to 0 (camera guard takes over)."""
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
        return camera_turn(self.vyaw)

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
