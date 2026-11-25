"""攝影機執行緒：遊戲畫面 → 虛擬相機 → VisionIPC，同一張畫面跑光流（車速、偏航率）。

從 opbridge/run.py 拆出來的 GTA6Bridge 的一部分：self 是 GTA6Bridge，狀態都在 GTA6Bridge.__init__ 建立。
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
    # ---------------------------------------------------------------- 攝影機執行緒
    def camera_loop(self) -> None:
        pacer = SendPacer(0.048)  # 兩張之間至少 48 ms、不追趕（見 frames.SendPacer：連送會讓 modeld 跳號 → commIssue）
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
                # 虛擬相機的時間補洞：上一張到這一張的自車運動（主迴圈最新的車速、偏航率，左正）
                if self.rec_phase:
                    self.packer.reset_fill()  # 脫困中（按住 R3 鏡頭朝後、倒車）：不累積歷史，結束時是乾淨的預先補洞
                motion = None
                if self.vc_last_t is not None and self.vc_vy is not None:
                    dt = min(0.2, max(0.0, t_src - self.vc_last_t))
                    motion = (self.vc_vy[0] * dt, self.vc_vy[1] * dt)
                self.vc_last_t = t_src
                tp = time.perf_counter()
                packed = self.packer.pack(nv12, motion, self._vcam_yaw(nv12), billboards=self._billboards())
                self.stats["pack_ms"] = (time.perf_counter() - tp) * 1000.0
                if self.frame_id % 4 == 0:  # 5 Hz：openpilot 看到的畫面縮圖給 tools/rp_view.py
                    try:
                        pk = self.packer
                        self.view_tx.send(view_thumbnail(pk.y[:pk.dst_h, :pk.dst_w], pk.uv[:pk.dst_h // 2, :pk.dst_w],
                                                         pk._model_rows, pk._model_cols))
                    except Exception:  # noqa: BLE001  顯示用，失敗不影響駕駛
                        pass
            else:
                packed = self.packer.pack(nv12)
            wait = pacer.wait_s(time.monotonic())  # 送出前才等：間隔 = max(48 ms, 每張的處理時間)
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
                v, r = meta["v"], meta["yaw"]  # 重播 opbridge 錄影：用當時的運動（可重複 A/B）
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
                    v, r = 0.0, 0.0  # 畫面完全沒變（還沒有任何估計）= 車停著
            # 脫困用的「有沒有在動」：取光流車速的絕對值（倒車時按住 R3 鏡頭朝後，正負號不可靠；車速濾波會把負值夾成 0）
            if v is not None:
                self.v_abs += 0.3 * (abs(v) - self.v_abs)
            # 光流離群值 → 用模型相機里程計（尺度學習過）取代
            if meta is None and time.monotonic() - self.co_v_t < 0.3:
                v = self.speed_xc.check(v, self.co_v)
            if self.rec_phase:
                self.ego_hold_until = time.monotonic() + 2.0  # R3 倒車鏡頭朝後：量到的是車頭
            ego_ok = (self.ego_finder is not None and v is not None and v >= self.ego_finder.cfg.v_min
                      and time.monotonic() > self.ego_hold_until)
            vq = self.vis_q  # YOLO 執行緒失敗時會設成 None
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
            if self.rec_q is not None and (mode == "all" or (  # drive：openpilot 接合中或在車上移動（走路、停著不錄）
                    mode == "drive" and (self.op_was_active or (abs(v or 0.0) > 1.0 and not self.on_foot))) or (
                    mode == "turns" and self.turn is not None and (self.turn.phase or self.lost_lane_latched))):
                try:
                    self.rec_q.put_nowait((self.frame_id, t_src, nv12, v, r))
                except queue.Full:
                    self.stats["rec_drop"] = self.stats.get("rec_drop", 0) + 1
            # 導航執行緒取樣率：循線（轉接層自己開）10 Hz、快到路口／停在沒車道的地方 5 Hz、平常 2 Hz
            follow = self.turn is not None and self.turn.manual
            nav_fast = self.turn is not None and (self.turn.phase in ("approach", "turn") or self.lost_lane_latched)
            if self.odo_q is not None and self.frame_id % (2 if follow else 4 if nav_fast else 10) == (1 if follow else 3):
                try:
                    self.odo_q.put_nowait((time.monotonic(), nv12))
                except queue.Full:
                    pass
            with self.lock:
                # 自己在開（openpilot 接合、沒在脫困）→ 用送出去的踏板限制車速估計的變化（見 state.accel_bounds）
                ab = accel_bounds(self.out[1], self.out[2]) if (self.driving and not self.rec_phase) else None
                self.motion.update(t_src, v, r, ab)
                if v is not None:
                    self.motion_wall_t = time.monotonic()
                    if self.calib is not None and not self.rec_phase:
                        self.calib.add_est(time.monotonic(), self.motion.m.v)

    def _vcam_yaw(self, nv12: np.ndarray) -> float:
        """虛擬相機要轉多少（度，右正）= 車頭相對追尾鏡頭的偏角（小地圖箭頭）。彎道裡鏡頭落後車頭（中位 4°、p90 8–17°），
        沒補償時模型量到的車道角度 ≈ 1.05 × 這個角（2026-11-20）。每兩張讀一次（約 2 ms）、指數平滑；讀不到、超過 25°
        （鏡頭被轉開、R3 往後看）或脫困中 → 慢慢回到 0（不補償，交給鏡頭保護）。"""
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
        """虛擬相機的車輛直立平面（--vcam-bb）：最新一次 YOLO（≤ 0.25 s）的車輛框 → 豎在接地距離的平面。
        地面投影把前車壓扁成路面補丁；錄影 A/B（tools/vcam_ab.py）：排隊路段模型的前車偵測率 70% → 97%。"""
        bd = self.bb_dets
        if self.args.vcam_bb != "on" or bd is None or time.monotonic() - bd[0] > 0.25 or self.rec_phase:
            return None
        try:
            return self.packer.billboard_boxes(bd[1], bd[2], self.packer.src.width, self.packer.src.height) or None
        except Exception:  # noqa: BLE001  畫不出來就照舊（地面投影）
            return None

    def _chase_view(self, now: float) -> bool:
        """畫面是不是「人在車上、鏡頭在車後」的追尾鏡頭（模擬器一定是）。"""
        if self.profile.sim:
            return True
        if self.on_foot or self._cam_misaligned(now, 10.0):
            return False
        # AEB 開著時 YOLO 每 2 張跑一次：2 s 內沒在正中央看到自己的車 = 選單、地圖、過場、坐公車…
        return self.aeb is None or self.vis_q is None or now - self.ego_seen_t <= 2.0
