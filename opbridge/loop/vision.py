"""YOLO 執行緒：前車確認、AEB 的障礙物、自車在畫面裡的位置、步行／騎車偵測。

從 opbridge/run.py 拆出來的 GTA6Bridge 的一部分：self 是 GTA6Bridge，狀態都在 GTA6Bridge.__init__ 建立。
"""

from __future__ import annotations

import queue
import time
import cv2
from opbridge.aeb import Cam as AebCam, obstacles as aeb_obstacles
from opbridge.egocar import near_traffic, on_foot, pick_ego, riding
from opbridge.egocar import fmt as fmt_rect
from opbridge.wrongway import yellow_lines
from opbridge.common import box_iou


class VisionMixin:
    def vision_loop(self) -> None:
        """背景 YOLO（原始追尾畫面，約 10 Hz）：
        - AEB：前方路徑上的車／人 → 距離 → Aeb.observe；
        - 自車遮擋：往前開時每 5 次取樣一次自己的車框 → 穩定且和目前不同 → 虛擬相機背景重建表。"""
        det = None
        ego_cfg = self.ego_finder.cfg if self.ego_finder is not None else self.settings["ego_finder"]
        while not self.exit.is_set():
            try:
                t, nv12, ego_ok = self.vis_q.get(timeout=0.5)
            except queue.Empty:
                continue
            bgr = cv2.cvtColor(nv12, cv2.COLOR_YUV2BGR_NV12)
            h, w = bgr.shape[:2]
            try:
                if det is None:
                    if self.ego_finder is not None:
                        det = self.ego_finder.detector
                    else:
                        from opgta6.vision.detector import ObjectDetector

                        det = ObjectDetector(conf=0.25)
                dets = det.detect(bgr)
            except Exception as e:  # noqa: BLE001
                print(f"[opbridge] YOLO failed ({e}): AEB off, ego mask stays as is -> disengaging", flush=True)
                self.vis_failed = True
                self.vis_q = None
                return
            ego_now = pick_ego(dets, w, h, ego_cfg)
            if self.args.exit_on_wanted_s > 0 and time.monotonic() - self.wanted_check_t > 1.0:
                self.wanted_check_t = time.monotonic()
                try:
                    from tools.wanted import is_wanted  # noqa: PLC0415

                    wd = is_wanted(bgr)
                except Exception:  # noqa: BLE001  通緝偵測壞掉不能拖垮 AEB
                    wd = False
                self.wanted_since = (self.wanted_since or self.wanted_check_t) if wd else None
            # 玩家在車外（被拖下車、車被搶回去）：連續 1 s 看到正中央是人、沒有自己的車 → 不送任何指令
            tv = time.monotonic()
            if ego_now is not None:
                self.ego_seen_t = tv
            if near_traffic(dets, w, h, ego_now):
                self.traffic_t = tv
            if riding(dets, w, h):
                self.bike_t = tv
            # 騎機車時從後面看，機車常被人擋住、YOLO 抓不到 → 看起來就是「中間一個人」（2026-11-22 海灘島路口：騎著車
            # 被判成步行、45 s 後結束這一輪）。最近 20 s 看過騎在兩輪車上 → 要連續 6 s 都像步行才算
            foot_need = 15.0 if self.args.bike else 6.0 if tv - self.bike_t < 20.0 else 1.0
            if on_foot(dets, w, h):
                self.foot_since = self.foot_since or tv
                self.veh_since = None
                if not self.on_foot and tv - self.foot_since > foot_need:
                    self.on_foot = True
                    print("[opbridge] player is on foot (not in a vehicle): no output until back in a car", flush=True)
            else:
                self.foot_since = None
                # 回到車上要連續 1.5 s 都看到自己的車：站在路邊時 YOLO 偶爾把旁邊的車當成自己的車，
                # 一閃就接合送搖桿 → 主角在路上走來走去（2026-11-20 第三輪）
                # 機車太窄、pick_ego 找不到：看到騎在兩輪車上、或 --bike 時不像步行就算回到車上
                if self.on_foot and (ego_now is not None or riding(dets, w, h) or self.args.bike):
                    self.veh_since = self.veh_since or tv
                    if tv - self.veh_since > 1.5:
                        self.on_foot = False
                        self.veh_since = None
                        self.ap_reset_why = "back in a vehicle"  # 可能是另一台車：鏡頭幾何不同，俯角重新校正
                        self.steer_id_reset = True  # 轉向特性也可能不同
                        self.gain_adapt_reset = True
                        print("[opbridge] player is back in a vehicle", flush=True)
                else:
                    self.veh_since = None
            # HUD 用：YOLO 這一張看到的全部東西（正規化框，最多 20 個，信心高的先）
            # HUD 不畫自己的車（內部仍用它量虛擬相機的遮擋框）
            boxes = []
            for d in sorted(dets, key=lambda d: -d.conf):
                b = [float(d.xyxy[0]) / w, float(d.xyxy[1]) / h, float(d.xyxy[2]) / w, float(d.xyxy[3]) / h]
                if ego_now is not None and box_iou(b, ego_now) > 0.5:
                    continue
                boxes.append((d.name, round(float(d.conf), 2), [round(q, 3) for q in b]))
            self.vis_dets = (time.monotonic(), boxes[:20], None)
            ego_bb = ego_now
            if ego_bb is None and getattr(self.packer, "ego_rect", None) is not None:
                x0e, y0e, x1e, y1e = self.packer.ego_rect
                ego_bb = (x0e + ego_cfg.margin_x, y0e + ego_cfg.margin_top, x1e - ego_cfg.margin_x, y1e - ego_cfg.margin_bottom)
            self.bb_dets = (time.monotonic(), [(d.name, float(d.conf), tuple(float(q) for q in d.xyxy)) for d in dets],
                            ego_bb or (0.40, 0.52, 0.60, 0.84))
            if self.ego_finder is not None and ego_ok:
                self.vis_n += 1
                if self.vis_n % 5 == 0:
                    self.ego_finder.add(t, ego_now)
                    rect = self.ego_finder.estimate(t)
                    if self.ego_finder.changed(rect, self.packer.ego_rect_wanted) and self.packer.set_ego_rect(rect):
                        print(f"[opbridge] ego-car mask -> {fmt_rect(rect)} (seen {self.ego_finder.n_seen}, "
                              f"missed {self.ego_finder.n_miss})", flush=True)
            if self.aeb is not None:
                ego = ego_now
                mr = None
                if getattr(self.packer, "ego_rect", None) is not None:
                    x0, y0, x1, y1 = self.packer.ego_rect  # 遮擋框含額外的邊 → 扣回 YOLO 框
                    mr = (x0 + ego_cfg.margin_x, y0 + ego_cfg.margin_top, x1 - ego_cfg.margin_x, y1 - ego_cfg.margin_bottom)
                if ego is None:
                    ego = mr
                elif mr is not None and box_iou(list(ego), list(mr)) > 0.2:
                    # 這一張的自車框 ∪ 長時間量到的自車框：聯結車的車頭被 YOLO 切成兩個框（下半「car」、上半臥鋪「truck」），
                    # 這一張只挑到其中一個 → 另一半被當成「被車頂擋住的前車」、算成 0 m → AEB 一直煞
                    # （2026-11-21 第五十五輪：曳引車在路口前停了 3 分鐘）。真的前車露在車頂線以上，大半在聯集框外，不受影響
                    ego = (min(ego[0], mr[0]), min(ego[1], mr[1]), max(ego[2], mr[2]), max(ego[3], mr[3]))
                ego = ego or (0.40, 0.52, 0.60, 0.84)  # 還沒量到：典型的轎車框
                pitch = self.packer.src_pitch_deg if self.profile.vcam is not None else self.chase.pitch_deg
                cam = AebCam(focal=self.chase.focal * w / self.chase.width, width=w, height=h,
                             height_m=self.chase.height_m, pitch_deg=pitch)
                # 走廊沿車頭方向（小地圖箭頭角）、照目前的路徑曲率彎（openpilot 或循線的）
                self.aeb.observe(time.monotonic(), aeb_obstacles(dets, ego, cam, self.aeb.cfg, heading_deg=self.arrow_deg,
                                                                 curv=self.path_curv, memo=self.aeb.memo,
                                                                 t=time.monotonic()),
                                 forward=not self.recovery.active and not self._cam_misaligned(time.monotonic(), 45.0))
            if self.wrongway is not None and not self.on_foot:
                self.ww_n += 1
                if self.ww_n % 2 == 0:
                    try:
                        pitch = self.packer.src_pitch_deg
                        others = [(float(d.xyxy[0]) / w, float(d.xyxy[1]) / h, float(d.xyxy[2]) / w, float(d.xyxy[3]) / h)
                                  for d in dets if d.name in ("car", "truck", "bus", "person", "motorcycle", "bicycle")]
                        lines = yellow_lines(bgr, self.chase.hfov_deg, self.chase.height_m, self.chase.x_m, pitch,
                                             ego_bb, self.arrow_deg, self.wrongway.cfg, exclude=others)
                    except Exception as e:  # noqa: BLE001  偵測壞掉不能拖垮 AEB
                        print(f"[opbridge] wrong-way check failed ({e}): off", flush=True)
                        self.wrongway = None
                        continue
                    tw = time.monotonic()
                    was = self.wrongway.active
                    self.wrongway.update(tw, lines)
                    self.ww_lines, self.ww_t = lines, tw
                    if self.wrongway.active != was:
                        print("[opbridge] wrong side of the road: yellow line on our right" if self.wrongway.active
                              else "[opbridge] right side of the road again (yellow line on our left)", flush=True)
