"""Recording: video, simulator ground truth, run.jsonl, HUD packets, terminal status line.

Part of GTA6Bridge split out of opbridge/run.py: self is the GTA6Bridge; all state is created in GTA6Bridge.__init__.
"""

from __future__ import annotations

import json
import math
import time
import cv2
import numpy as np
from opbridge.common import EGO_X_M, KPH
from opbridge.supervisor import route_shift


class RecorderMixin:
    def _route_side_log(self) -> list | None:
        """[shift of the GPS line (m, left positive), strip that is not road in between (m), on the wrong side]: RouteSide."""
        if self.route_xy is None or time.monotonic() - self.route_xy[0] > 1.0:
            return None
        y = route_shift(self.route_xy[1])
        return None if y is None else [round(y, 1), None if self.route_strip is None else round(self.route_strip, 1), int(self.route_side.wrong)]

    def record_loop(self) -> None:
        """Frames sent to openpilot → frames.mp4 (hardware H.264);
        per-frame time and motion → frames.jsonl (for replay A/B)."""
        p = self.log_dir / "frames.mp4"
        wr = cv2.VideoWriter(str(p), cv2.VideoWriter_fourcc(*"avc1"), 20.0, (1920, 1080))
        if not wr.isOpened():
            wr = cv2.VideoWriter(str(p), cv2.VideoWriter_fourcc(*"mp4v"), 20.0, (1920, 1080))
        with open(self.log_dir / "frames.jsonl", "w") as fh:
            while True:
                item = self.rec_q.get()
                if item is None:
                    break
                fid, t_src, nv12, v, r = item
                wr.write(cv2.cvtColor(nv12, cv2.COLOR_YUV2BGR_NV12))
                fh.write(json.dumps({"frame": fid, "t": round(t_src, 4), "v": v, "yaw": r}) + "\n")
        wr.release()

    def gt_loop(self) -> None:
        """Simulator ground truth (opgta6.sim --gt-port) → gt.jsonl: lane offset, speed, off-road, collisions; for
        closed-loop regression tests."""
        import socket

        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        sock.bind(("127.0.0.1", self.args.gt_port))
        sock.settimeout(0.5)
        with open(self.log_dir / "gt.jsonl", "w") as fh:
            n = 0
            while not self.exit.is_set():
                try:
                    data = sock.recv(65536)
                except OSError:
                    continue
                n += 1
                if n % 6:  # simulator 120 Hz → store 20 Hz
                    continue
                try:
                    g = json.loads(data)
                except ValueError:
                    continue
                g["t_bridge"] = round(time.monotonic(), 3)
                fh.write(json.dumps({k: g.get(k) for k in ("t_bridge", "sim_t", "v", "lat_offset_m", "heading_err_rad",
                                                          "offroad", "collision", "collisions", "lane", "wrong_side",
                                                          "lead", "road_curvature", "progress_m")}) + "\n")
        sock.close()

    def _log(self, t: float, sd, v: float, a: float, yaw: float) -> None:
        cc = self.car.sm["carControl"]
        md = self.sm["modelV2"]
        rs = self.sm["radarState"]
        cs = self.sm["carState"]
        lead_m = md.leadsV3[0] if len(md.leadsV3) else None
        # Lateral position of the lane lines at the ego car's center: the model's origin is the camera (EGO_X_M behind
        # the car center), so interpolate at x = EGO_X_M
        ll = lw = lz = None
        if len(md.laneLines) == 4 and len(md.laneLines[1].x) > 1:
            ll = [round(float(np.interp(EGO_X_M, list(md.laneLines[i].x), list(md.laneLines[i].y))), 3) for i in (1, 2)]
            # Ego lane width at 10 m / 30 m: equal if the ground geometry
            # (pitch) is right; wrong pitch → wider or narrower far away
            lw = [round(float(np.interp(xq, list(md.laneLines[2].x), list(md.laneLines[2].y))
                              - np.interp(xq, list(md.laneLines[1].x), list(md.laneLines[1].y))), 3) for xq in (10.0, 30.0)]
            # Mean height of the two ego lane lines at 10 m / 30 m: when the ground is reprojected crooked (wrong
            # pitch), the model sees it as uphill or downhill
            lz = [round(float(np.mean([np.interp(xq, list(md.laneLines[i].x), list(md.laneLines[i].z)) for i in (1, 2)])), 3)
                  for xq in (10.0, 30.0)]
        lo = rs.leadOne
        rec = {
            "t": round(t, 3), "tm": round(time.monotonic(), 3), "frame": self.frame_id, "v": round(v, 3), "a": round(a, 3), "yaw": round(yaw, 4),
            "active": sd.active, "engageable": sd.engageable, "state": str(sd.state), "alert": sd.alertText1,
            "guard": self.guard, "video_age": round(self._video_age(time.monotonic()), 2), "v_cruise": float(cs.vCruise), "v_ego": round(float(cs.vEgo), 3),
            "curv": float(cc.actuators.curvature), "accel": float(cc.actuators.accel),
            "a_tgt": float(self.sm["longitudinalPlan"].aTarget),
            "md_curv": float(md.action.desiredCurvature), "md_accel": float(md.action.desiredAcceleration),
            "md_stop": bool(md.action.shouldStop), "md_frame": int(md.frameId),
            "md_ms": round(float(md.modelExecutionTime) * 1e3, 1), "md_drop": round(float(md.frameDropPerc), 1),
            "on_foot": bool(self.on_foot),
            "lane_probs": [round(float(p), 3) for p in md.laneLineProbs],
            "ll": ll, "lw": lw, "lz": lz,
            "ap_res": round(self.ap_res, 3) if time.monotonic() - self.ap_res_t < 0.5 else None,
            "lead_m": None if lead_m is None else [round(float(lead_m.x[0]), 2), round(float(lead_m.y[0]), 2),
                                                   round(float(lead_m.v[0]), 2), round(float(lead_m.prob), 3)],
            "lead": [round(float(lo.dRel), 2), round(float(lo.yRel), 2), round(float(lo.vLead), 2), round(float(lo.modelProb), 3)]
            if lo.present else None,
            # the model's path: sideways position 10 / 20 / 30 m ahead (None beyond its end), to judge the "GPS line bends away" rule
            "mp": [round(float(np.interp(xq, list(md.position.x), list(md.position.y))), 2)
                   if len(md.position.x) > 1 and xq <= float(md.position.x[-1]) else None for xq in (10.0, 20.0, 30.0)],
            "bend": None if self.bend_away.diff_m is None else round(float(self.bend_away.diff_m), 1),
            "events": [str(e.name) for e in self.sm["onroadEvents"]],
            "lat_delay": float(self.sm["lateralDelay"].lateralDelay),
            "vyaw": round(self.vyaw, 2),
            "rpy": [round(float(q), 4) for q in self.sm["extrinsicsCalibration"].rpyCalib],
            "cal": str(self.sm["extrinsicsCalibration"].calStatus),
            "out": [round(o, 3) for o in self.out], "flow_ms": round(self.stats["flow_ms"], 1),
            "pack_ms": round(self.stats.get("pack_ms", 0.0), 1), "gap_ms": round(self.stats.get("send_gap_ms", 0.0), 1),
            "lead_ms": round(self.stats.get("lead_ms", 0.0), 1), "even": int(self.settings["picture"].even), "roof_on": int(self.settings["ego_finder"].roof),
            "cam_miss": self.stats["cam_miss"],
            # speed from the picture alone, last distance read on the minimap (m) and how old it is (s): RouteSpeed
            "v_pic": None if self.motion.speed.v is None else round(float(self.motion.speed.v), 3),
            "route_m": None if self.route_read is None else self.route_read[1],
            "route_age": None if self.route_read is None else round(time.monotonic() - self.route_read[0], 2),
            # chase camera of this vehicle against the profile's (1 = the same), and the speed scale the lane width alone gives
            "geo_k": round(self.geo_k, 3),
            "s_width": None if self.cam_height is None or self.cam_height.by_width is None else round(self.cam_height.by_width, 3),
            "stands": int(self.stands.on),
            "v_flow": None if self.v_flow_raw is None else round(float(self.v_flow_raw), 3),
            "fuel": 2 if self.fuel.empty else int(self.fuel.low), "rec": self.rec_phase, "rec_count": self.recovery.count, "rec_lv": self.recovery.level, "rec_hint": self._stuck_side(time.monotonic()),
            "block": self.engage_block, "lane_deg": None if self.lane_deg is None else round(self.lane_deg, 1),
            "lane_src": self.lane_src, "route_deg": None if self.route_deg is None else round(self.route_deg, 1),
            "offroad": (None if self.offroad.last is None else
                        [round(self.offroad.last[0], 2), round(self.offroad.last[1], 2), self.offroad.active(time.monotonic())]),
            "route_side": self._route_side_log(),
            "oncoming": [int(self.oncoming.wrong), *(self.oncoming.count(time.monotonic(), s) for s in ("right", "left"))],
            # seconds since a vehicle went our way on our left / in our lane (None: not within a minute; oncoming.py same_min_u)
            "same_age": (None if time.monotonic() - getattr(self.oncoming, "last_same", -1e9) > 60.0
                         else round(time.monotonic() - self.oncoming.last_same, 1)),
            "cross": int(self.cross.hold),
            "side_hold": int(self.side_hold.hold),
            "side_guard": int(self.side_hold.guard),
            "red": int(time.monotonic() - self.red_light_t < 1.5), "red_conf": round(self.red_conf, 2), "red_colour": int(self.red_by_colour), "green": int(time.monotonic() < self.green_until), "red_hold": int(self.red_hold.holding), "passes": self.passing.count(), "side_road": None if self.side_road is None or self.side_road.last is None else round(self.side_road.last, 1), "no_side_road": int(self.no_side_road and not self.red_hold.driven), "red_wait": int(self.stopped_blind.waiting), "crawl_stop": int(self.crawl_stop.holding), "op_slow": round(self.op_slow, 2), "in_junction": int(self.in_junction),
            "yaw_src": self.yaw_src,
            "src_pitch": round(self.packer.src_pitch_deg, 2) if self.profile.vcam is not None else None,
            # virtual camera metres left of the car's centre line: the car sits this much right of openpilot's lane lines
            "vcam_y": round(self.packer.vc.y_m, 3) if self.profile.vcam is not None else None,
            "ego_rect": ([round(x, 3) for x in self.packer.ego_rect] if self.profile.vcam is not None
                         and self.packer.ego_rect is not None else None),
            "roof": round(self.ego_finder.roof.top, 4) if self.ego_finder is not None and self.ego_finder.roof.top is not None else None,
            "mask_top": round(self.mask_margin_top, 4),
            "v_tgt": round(self.v_tgt, 2), "v_corr": round(self.speed_pred.corr, 2) if self.speed_pred is not None else None, "thr_i": round(self.speed_tracker.i, 3), "spd_scale": round(self.speed_scale, 3),
            "nav": None if self.turn is None else [self.turn.phase, self.turn.side, self.turn.dist,
                                                   round(self.turn.turned_deg, 1)],
            "line_lane": None if self.line_lane.off_m is None else [round(self.line_lane.off_m, 2), self.line_lane.side, self.line_lane.room],
            "keep": None if self.keep is None else [self.keep.phase, self.keep.side, self.keep.changes],
            "arrow": None if self.arrow is None or self.arrow[1] is None else round(self.arrow[1], 1),
            "dest": (None if self.arrival is None or not self.arrival.phase else
                     [self.arrival.phase, None if self.arrival.left is None else round(self.arrival.left, 1), round(self.arrival.togo, 1),
                      self.arrival.px[-1][1] if self.arrival.px else None]),
            "north": (round(-math.degrees(self.compass.h) % 360.0, 1)  # camera bearing
                      if self.compass.t is not None and self.compass.t - self.compass.seen_t < 1.0 else None),
            "odo_age": round(time.monotonic() - self.odo_done_t, 2),  # seconds since the minimap reader's last reading
            "line_y": round(self.line_y, 2), "map_k": round(self.map_scale.k, 2),
            "fol": self.follower.info if self.turn is not None and self.turn.manual else None,
            # Route line: updated how many seconds ago, present or not,
            # point count (tells "no route" apart: unreadable vs stale)
            # TurnLoop: how much more the car turns than it was sent (1/km), model speed / ours, curvature sent (1/km)
            "tbias": None if self.turn_loop is None else round(1000 * self.turn_loop.value / max(v, 1.0), 3),
            "tspeed": None if self.turn_loop is None else round(self.turn_loop.ratio, 3),
            "k_sent": round(1000 * self.k_sent, 3),
            "lga": None if self.gain_adapt is None else [round(x, 3) for x in self.gain_adapt.scales],
            "sid": None if self.steer_id.lag is None else [round(self.steer_id.lag, 2), round(self.steer_id.gain, 2),
                                                           round(self.steer_id.corr, 2), self.steer_id.n],
            "rxy": None if self.route_xy is None else [round(time.monotonic() - self.route_xy[0], 1),
                                                      None if self.route_xy[1] is None else len(self.route_xy[1])],
            # Wrong-way detection: this frame (left/right/both/on/none), pending,
            # takeover active, yellow line lateral position (m, left positive)
            "ww": None if self.wrongway is None else [self.wrongway.last, int(self.wrongway.active), int(self.ww_latched),
                                                      [round(q.y_m, 1) for q in self.ww_lines], [round(q.y_m, 1) for q in self.ww_dim],
                                                      [round(q.y_m, 1) for q in self.ww_left],
                                                      # [y, blue/red, green/red, road light] of the lines on the right: kept, white
                                                      [[[round(q.y_m, 1), *(round(c, 3) for c in q.paint)] for q in ls if q.paint]
                                                       for ls in (self.ww_lines, self.ww_white)],
                                                      int(time.monotonic() - self.wrongway.crossed_t < 1.0)],  # we drove over it
            "blinker": [bool(cs.leftBlinker), bool(cs.rightBlinker)],
            "desire": [round(float(q), 2) for q in self.sm["modelV2"].meta.desireState],
            "aeb": None if self.aeb is None or self.aeb.obs is None else
            [self.aeb.mode, round(self.aeb.obs.gap_m, 2), self.aeb.obs.name, self.aeb.obs.how, round(self.aeb.obs.lat_m, 2),
             round(time.monotonic() - self.aeb.obs_t, 2)],
            "co_v": None if not len(self.sm["cameraOdometry"].trans) else round(float(self.sm["cameraOdometry"].trans[0]), 3),
            "co_vstd": None if not len(self.sm["cameraOdometry"].transStd) else round(float(self.sm["cameraOdometry"].transStd[0]), 3),
        }
        self.log.write(json.dumps(rec) + "\n")

    def _hud(self, sd, v: float, yaw: float | None = None) -> None:
        """HUD status packet (opbridge/hud.py): the model's lane lines /
        road edges / path (device frame), lead car, AEB, state and reasons."""
        md = self.sm["modelV2"]
        sel = slice(0, 33, 2)

        def line(ln):
            return [[round(float(q), 2) for q in list(arr)[sel]] for arr in (ln.x, ln.y, ln.z)]

        lo = self.sm["radarState"].leadOne
        aeb = None
        if self.aeb is not None and self.aeb.obs is not None and time.monotonic() - self.aeb.obs_t < 0.5:
            o = self.aeb.obs
            aeb = {"mode": self.aeb.mode, "gap": round(o.gap_m, 1), "name": o.name, "box": [round(q, 3) for q in o.box]}
        vc = self.profile.vcam
        pkt = {
            "state": "engaged" if sd.active else ("ready" if sd.engageable else "not_ready"),
            "v_kph": round(v * KPH, 1), "set_kph": round(float(self.sm["carState"].vCruise), 0),
            "lead": [round(float(lo.dRel), 1), round(float(lo.yRel), 2)] if lo.present else None,
            "r2c": round(self.profile.ego_front_m - self.profile.cam_x_m(), 2),
            "lanes": [line(ln) for ln in md.laneLines] if len(md.laneLines) == 4 else [],
            "lane_probs": [round(float(q), 2) for q in md.laneLineProbs],
            "edges": [line(e) for e in md.roadEdges] if len(md.roadEdges) == 2 else [],
            "edge_stds": [round(float(q), 2) for q in md.roadEdgeStds],
            "path": line(md.position) if len(md.position.x) else None,
            "aeb": aeb, "rec": self.rec_phase, "guard": self.guard,
            "dets": (self.vis_dets[1] if self.vis_dets is not None and time.monotonic() - self.vis_dets[0] < 0.5 else []),
            "ego_box": (list(self.vis_dets[2]) if self.vis_dets is not None and self.vis_dets[2] is not None
                        and time.monotonic() - self.vis_dets[0] < 0.5 else None),
            "hold": (self.engage_block if not sd.active
                     else "Driver gas override: openpilot still steering" if self.gas_override
                     else f"No lane markings: max {self.args.unmarked_kph:.0f} km/h"
                     if (self.unmarked or time.monotonic() - max(self.lane_seen_t, self.lane_one_t) > 3.0) else ""),
            "alert": sd.alertText1,
            "notice": self.settings.notice_text(time.monotonic()),
            "pitch": round(self.packer.src_pitch_deg if vc is not None else self.chase.pitch_deg, 2),
            "spd_scale": round(self.speed_scale, 3),
            "assist": None if self.arm_sw is None else ("on" if self.arm_sw.armed else "off"),
            "arm_button": self.args.arm_button.upper(),
            "nav": None if self.turn is None or not self.turn.phase or self.turn.phase == "cooldown" else
            {"phase": self.turn.phase, "side": self.turn.side, "dist": self.turn.dist,
             "route_dir": self.route_cue[1]["dir"] if self.route_cue and self.route_cue[1] else None,
             "follow": self.follower.info if self.turn.manual else None},
            "keep": None if self.keep is None or not self.keep.phase else {"phase": self.keep.phase, "side": self.keep.side},
            "ego": ("yolo" if self.packer.ego_rect else "boxes") if vc is not None else "-",
            "chase": {"hfov": self.chase.hfov_deg, "h": self.chase.height_m, "x": self.chase.x_m},
            "vcam": {"x": vc.x_m if vc is not None else self.chase.x_m, "h": vc.height_m if vc is not None else self.chase.height_m},
            # For external advisor programs: ego motion (m/s, rad/s left
            # positive), ego box in the chase camera, time (time.monotonic)
            "tm": round(time.monotonic(), 3), "v": round(float(v), 3),
            "md_ms": round(float(md.modelExecutionTime) * 1e3, 1), "md_drop": round(float(md.frameDropPerc), 1),
            "yaw": None if yaw is None else round(float(yaw), 4),
            "ego_rect": ([round(x, 3) for x in self.packer.ego_rect]
                         if vc is not None and self.packer.ego_rect is not None else None),
        }
        self.hud.send(pkt)
        self.hud_advisor.send(pkt)
        if self.hud_log is not None:
            pkt["frame"], pkt["md_frame"] = self.frame_id, int(md.frameId)
            self.hud_log.write(json.dumps(pkt, separators=(",", ":")) + "\n")

    def _print(self, t: float, sd, v: float, yaw: float, engaged_once: bool) -> None:
        cc = self.car.sm["carControl"]
        step, since = self.odo_step
        if self.odo_q is not None and step != "idle" and time.monotonic() - since > 1.5 and since != self.odo_stall_said:
            self.odo_stall_said = since  # once per stuck step
            print(f"[opbridge] minimap reader: step '{step}' has taken {time.monotonic() - since:.1f} s so far "
                  f"(last reading {time.monotonic() - self.odo_done_t:.1f} s ago)", flush=True)
        lo = self.sm["radarState"].leadOne
        ev = ",".join(str(e.name) for e in self.sm["onroadEvents"])[:90]
        lead = f"lead {lo.dRel:4.1f}m" if lo.present else "no lead"
        mode = "ENGAGED" if sd.active else ("ready" if sd.engageable else "not ready")
        print(f"[status] t={t:6.1f} {mode:9s} v={v * KPH:5.1f}km/h set={self.sm['carState'].vCruise:5.1f} "
              f"yaw={yaw:+.3f} curv={cc.actuators.curvature:+.4f} acc={cc.actuators.accel:+.2f} "
              f"out=({self.out[0]:+.2f},{self.out[1]:.2f},{self.out[2]:.2f}) {lead} frames={self.stats['frames']} "
              f"{('cam_pitch=%.2f ego=%s ' % (self.packer.src_pitch_deg, 'yolo' if self.packer.ego_rect else 'boxes')) if self.profile.vcam is not None else ''}"
              f"{('RECOVERY: ' + self.rec_phase) if self.rec_phase else ''} "
              f"{self.aeb.describe() if self.aeb is not None else ''} "
              f"{('hold: ' + self.engage_block) if self.engage_block and not sd.active else ''} "
              f"{('guard: ' + self.guard) if self.guard else ''} {('alert: ' + sd.alertText1) if sd.alertText1 else ''} [{ev}]",
              flush=True)
