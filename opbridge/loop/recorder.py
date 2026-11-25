"""記錄：錄影、模擬器真值、run.jsonl、HUD 封包、終端狀態列。

從 opbridge/run.py 拆出來的 GTA6Bridge 的一部分：self 是 GTA6Bridge，狀態都在 GTA6Bridge.__init__ 建立。
"""

from __future__ import annotations

import json
import time
import cv2
import numpy as np
from opbridge.common import EGO_X_M, KPH


class RecorderMixin:
    def record_loop(self) -> None:
        """送進 openpilot 的畫面 → frames.mp4（硬體 H.264），每張的時間與運動 → frames.jsonl（重播 A/B 用）。"""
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
        """模擬器真值（opgta6.sim --gt-port）→ gt.jsonl：車道偏移、車速、出界、碰撞，閉環回歸測試用。"""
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
                if n % 6:  # 模擬器 120 Hz → 存 20 Hz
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
        # 車道線在「自車中心」的橫向位置：模型座標原點是鏡頭（在車身中心後 EGO_X_M），取 x = EGO_X_M 內插
        ll = lw = lz = None
        if len(md.laneLines) == 4 and len(md.laneLines[1].x) > 1:
            ll = [round(float(np.interp(EGO_X_M, list(md.laneLines[i].x), list(md.laneLines[i].y))), 3) for i in (1, 2)]
            # 自車車道在 10 m／30 m 的寬度：地面幾何（俯角）對的話兩者相同；俯角錯 → 遠處變寬或變窄
            lw = [round(float(np.interp(xq, list(md.laneLines[2].x), list(md.laneLines[2].y))
                              - np.interp(xq, list(md.laneLines[1].x), list(md.laneLines[1].y))), 3) for xq in (10.0, 30.0)]
            # 自車車道兩條線在 10 m／30 m 的平均高度：地面被重投影歪了（俯角錯）時，模型會把它看成上坡或下坡
            lz = [round(float(np.mean([np.interp(xq, list(md.laneLines[i].x), list(md.laneLines[i].z)) for i in (1, 2)])), 3)
                  for xq in (10.0, 30.0)]
        lo = rs.leadOne
        rec = {
            "t": round(t, 3), "tm": round(time.monotonic(), 3), "frame": self.frame_id, "v": round(v, 3), "a": round(a, 3), "yaw": round(yaw, 4),
            "active": sd.active, "engageable": sd.engageable, "state": str(sd.state), "alert": sd.alertText1,
            "guard": self.guard, "v_cruise": float(cs.vCruise), "v_ego": round(float(cs.vEgo), 3),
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
            "events": [str(e.name) for e in self.sm["onroadEvents"]],
            "lat_delay": float(self.sm["lateralDelay"].lateralDelay),
            "vyaw": round(self.vyaw, 2),
            "rpy": [round(float(q), 4) for q in self.sm["extrinsicsCalibration"].rpyCalib],
            "cal": str(self.sm["extrinsicsCalibration"].calStatus),
            "out": [round(o, 3) for o in self.out], "flow_ms": round(self.stats["flow_ms"], 1),
            "pack_ms": round(self.stats.get("pack_ms", 0.0), 1), "gap_ms": round(self.stats.get("send_gap_ms", 0.0), 1),
            "cam_miss": self.stats["cam_miss"],
            "v_replaced": self.speed_xc.replaced, "co_ratio": round(self.speed_xc.ratio(), 3),
            "rec": self.rec_phase, "rec_count": self.recovery.count, "rec_lv": self.recovery.level, "rec_hint": self._stuck_side(time.monotonic()),
            "block": self.engage_block, "lane_deg": None if self.lane_deg is None else round(self.lane_deg, 1),
            "lane_src": self.lane_src, "route_deg": None if self.route_deg is None else round(self.route_deg, 1),
            "yaw_src": self.yaw_src,
            "src_pitch": round(self.packer.src_pitch_deg, 2) if self.profile.vcam is not None else None,
            "ego_rect": ([round(x, 3) for x in self.packer.ego_rect] if self.profile.vcam is not None
                         and self.packer.ego_rect is not None else None),
            "v_tgt": round(self.v_tgt, 2), "thr_i": round(self.speed_tracker.i, 3), "spd_scale": round(self.speed_scale, 3),
            "nav": None if self.turn is None else [self.turn.phase, self.turn.side, self.turn.dist,
                                                   round(self.turn.turned_deg, 1)],
            "keep": None if self.keep is None else [self.keep.phase, self.keep.side, self.keep.changes],
            "arrow": None if self.arrow is None or self.arrow[1] is None else round(self.arrow[1], 1),
            "line_y": round(self.line_y, 2), "veto": round(self.veto_x, 1),
            "fol": self.follower.info if self.turn is not None and self.turn.manual else None,
            # 導航線：幾秒前更新的、有沒有、點數（判斷「沒有路線」是讀不到還是沒更新）
            "lga": None if self.gain_adapt is None else [round(x, 3) for x in self.gain_adapt.scales],
            "sid": None if self.steer_id.lag is None else [round(self.steer_id.lag, 2), round(self.steer_id.gain, 2),
                                                           round(self.steer_id.corr, 2), self.steer_id.n],
            "rxy": None if self.route_xy is None else [round(time.monotonic() - self.route_xy[0], 1),
                                                      None if self.route_xy[1] is None else len(self.route_xy[1])],
            # 逆向偵測：這一張（left/right/both/on/none）、判定中、接管中、黃線橫向位置（m，左正）
            "ww": None if self.wrongway is None else [self.wrongway.last, int(self.wrongway.active), int(self.ww_latched),
                                                      [round(q.y_m, 1) for q in self.ww_lines]],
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
        """HUD 狀態包（opbridge/hud.py）：模型的車道線／路緣／路徑（device frame）、前車、AEB、狀態與原因。"""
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
                     if (self.unmarked or time.monotonic() - self.lane_seen_t > 3.0) else ""),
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
            # 給外接的顧問程式：自車運動（m/s、rad/s 左正）、追尾鏡頭裡的自車框、時間（time.monotonic）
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
