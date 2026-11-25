"""導航：OCR 轉彎指示、車道方向、循線（pure pursuit 追導航線）、路口等待、路線探測。

從 opbridge/run.py 拆出來的 GTA6Bridge 的一部分：self 是 GTA6Bridge，狀態都在 GTA6Bridge.__init__ 建立。
"""

from __future__ import annotations

import math
import queue
import time
import cv2
import numpy as np
from opgta6.protocol import BTN_R3, CMD_AUTOPILOT, Pad
from opbridge.navinstr import arrow_heading, read_turn, rotate_route, route_cues
from opbridge.routeodo import read_route_distance, save_scale
from opbridge.turnassist import (lane_line_offset, offset_path, route_is_behind, route_side)
from opbridge.wrongway import recovery_path
from opbridge.state import (lane_heading_deg)
from opbridge.common import EGO_X_M


class NavMixin:
    def odo_loop(self) -> None:
        """背景（2 Hz）：導航 OCR。轉彎指示 → TurnAssist；剩餘距離 → 車速比例校正器（窗口有結果就換比例）。"""
        while not self.exit.is_set():
            try:
                t, nv12 = self.odo_q.get(timeout=0.5)
            except queue.Empty:
                continue
            bgr = cv2.cvtColor(nv12, cv2.COLOR_YUV2BGR_NV12)
            if self.turn is not None:
                self.odo_n += 1
                follow = self.turn.manual
                if not follow or self.odo_n % 3 == 0:  # 循線（10 Hz）時 OCR 只做三分之一
                    try:
                        self.turn_instr = (time.monotonic(), read_turn(bgr))
                    except Exception:  # noqa: BLE001  讀不到就當沒有指示
                        self.turn_instr = (time.monotonic(), None)
                    try:
                        self.route_cue = (time.monotonic(), route_cues(bgr, self.nav_minimap))
                    except Exception:  # noqa: BLE001
                        self.route_cue = (time.monotonic(), None)
                # 小地圖導航線（鏡頭座標）→ 車頭座標：轉的角度 = 小地圖上玩家箭頭的方向
                res = None
                try:
                    a = arrow_heading(bgr)
                    res = self.nav_route.process(bgr)
                    rc = res.route_xy if res.found else None
                    ap = getattr(res, "approach_xy", None)
                    d_ap = math.hypot(ap[0], ap[1]) if ap is not None else 0.0
                    if rc is None and 1.0 < d_ap < 35.0:  # 太遠就不直線穿過去（院子、柵欄、田地會把車撞壞）
                        # 路線在旁邊、離箭頭太遠（停在草地、停車場、路邊），或只看得到很短一段（路線往車後走、出了小地圖）：
                        # 往最近的路線點那個方向開（至少 15 m 長的直線；在車後就是繞一圈掉頭），接上了小地圖就會給出
                        # 真正的路線（2026-11-20：路線就在旁邊，卻因為「沒有路線」停在原地等）
                        L_ap = max(d_ap, 15.0)
                        n_ap = max(2, int(L_ap))
                        ux, uy = ap[0] / d_ap, ap[1] / d_ap
                        rc = np.stack([np.linspace(0.0, ux * L_ap, n_ap), np.linspace(0.0, uy * L_ap, n_ap)], axis=1)
                    if rc is not None:
                        self.real_route_t = time.monotonic()
                    elif time.monotonic() - self.real_route_t > 8.0 and a is not None and abs(a) < 35.0:
                        # 小地圖沒畫出路線（停車場、高架橋下：從玩家到路網的那段不畫），但看得到青色（邊緣的目的地圖釘、
                        # 斷掉的路線）：往那個方向開 15 m 的短路徑交給循線，接上路網後小地圖就會畫出真正的路線。
                        # 也當作「有目的地」（剩餘距離的字被小地圖圖示蓋住時讀不到）。
                        # 2026-11-21 第七十八輪：高架橋下的自助倉庫空地，90 s 停著不動
                        from opbridge.minimap_dest import cyan_direction  # noqa: PLC0415

                        cd = cyan_direction(bgr)
                        if cd is not None:
                            self.dest_seen_t = time.monotonic()
                            th = math.radians(cd[0])  # 鏡頭座標（右正）
                            rc = np.stack([np.linspace(0.0, 15.0 * math.cos(th), 15),
                                           np.linspace(0.0, -15.0 * math.sin(th), 15)], axis=1)
                except Exception as e:  # noqa: BLE001
                    a, rc = None, None
                    res = None
                    if time.monotonic() - getattr(self, "_route_err_t", -1e9) > 10.0:
                        self._route_err_t = time.monotonic()
                        print(f"[opbridge] minimap route failed: {e!r}", flush=True)
                if rc is None and res is not None and time.monotonic() - getattr(self, "_route_dbg_t", -1e9) > 10.0:
                    self._route_dbg_t = time.monotonic()
                    print(f"[opbridge] minimap route: none ({res.reason}, approach {res.approach_xy})", flush=True)
                tn = time.monotonic()
                if a is not None and abs((a - self.arrow_deg + 180.0) % 360.0 - 180.0) > 40.0:
                    # 一次跳 40° 以上：要下一筆也在附近才採用（偵測偶爾讀錯；真的轉了——例如 R3 重設鏡頭——下一筆就確認）
                    pend, self.arrow_pending = self.arrow_pending, a
                    if pend is None or abs((a - pend + 180.0) % 360.0 - 180.0) > 15.0:
                        a = None
                else:
                    self.arrow_pending = None
                self.arrow = (tn, a)
                if a is not None:
                    self.arrow_deg = a
                self.route_xy = (tn, rotate_route(rc, self.arrow_deg) if rc is not None else None)
                if rc is not None:
                    self.route_seen_t = tn
                if self.route_xy[1] is not None and self.lane_hold and not follow:
                    yl = lane_line_offset(self.route_xy[1])  # openpilot 保持車道時：導航線在車旁哪裡
                    if yl is not None:
                        self.line_samples.append((tn, yl))
                if follow:
                    continue  # 循線時不做距離校正（省時間）
            self.odo_k += 1
            if self.odo_k % 4 == 0 or not (self.calib is None or self.rec_phase):
                lab = read_route_distance(bgr)  # 小地圖上的剩餘距離：讀得到 = 有設目的地（路線探測用）
                if lab is not None:
                    self.dest_seen_t = time.monotonic()
            else:
                lab = None
            if self.calib is None or self.rec_phase:
                continue  # 脫困倒車：導航距離會變大
            if lab is None:
                continue
            old = self.speed_scale
            new = self.calib.add_gt(t, lab[0])
            if new is not None:
                self.speed_scale = new
                save_scale(new, self.profile.name)
                print(f"[opbridge] speed scale {old:.3f} -> {new:.3f} ({self.calib.last_info})", flush=True)

    def _junction_hold(self, now: float, v: float, sd) -> None:
        """沒有標線、沒有導航路線的地方被模型煞停（路口、路的盡頭）→ 停住等駕駛。openpilot 沒有導航不會在路口轉，
        放開巡航就是直直穿過路口（2026-11-20 撞進對面的樹籬）。有路線時交給循線轉彎；看得到車道、車被開走、
        或駕駛重新按兩下 Create（表示「我來負責，走」）就解除。"""
        md = self.sm["modelV2"]
        if float(md.action.desiredAcceleration) <= -0.6:
            self.e2e_brake_t = now
        rx = self.route_xy
        has_route = rx is not None and rx[1] is not None and now - rx[0] < 2.0
        # 「有導航」看最近 15 s 有沒有讀到路線（route_seen_t 在導航執行緒更新）：路線常常短暫讀不到（土坡上、小地圖被圖示蓋住、路線往車後走），
        # 讀不到的那幾秒不能就當作「沒有導航、停在路口等駕駛」——2026-11-20 第十三輪：路線斷 2 s → 卡在原地 60 s 以上
        route_recent = now - self.route_seen_t < 15.0
        # 前面 25 m 內有車 = 在排隊（前車擋住車道線），不是路口（2026-11-20：塞車時誤觸發、1 s 後又解除）
        lo = self.sm["radarState"].leadOne
        if (bool(lo.present) and float(lo.dRel) < 25.0) or (
                self.aeb is not None and self.aeb.obs is not None and now - self.aeb.obs_t < 0.5 and self.aeb.obs.gap_m < 15.0):
            self.obstacle_t = now
        # 3 s 的記憶：YOLO 偵測會閃斷（2026-11-20：AEB 從 10 m 煞到 0 m 停在前車後面，停下那一刻剛好沒偵測到 → 誤判成路口）
        queue = now - self.obstacle_t < 3.0
        if not self.junction_hold:
            # 模型在停下前 2 s 內刻意煞過（路口：234 s 急煞 → 236.5 s 停）；撞到東西突然停下不算（平交道側撞：上次煞車 5 s 前）
            if (sd.active and v < 0.5 and self.lane_src == "none" and now - self.e2e_brake_t < 2.0 and not route_recent
                    and not queue and not (self.turn is not None and self.turn.active)):
                self.junction_hold = True
                self.junction_clear_t = None
                print("[opbridge] stopped where the road has no lane and there is no GPS route (junction / road end) "
                      "-> holding; take over, or set a GPS route", flush=True)
            return
        clear = self.lane_src != "none" or has_route or v > 2.0
        self.junction_clear_t = (self.junction_clear_t or now) if clear else None
        if self.junction_clear_t is not None and now - self.junction_clear_t > 1.0:
            self.junction_hold = False
            print("[opbridge] junction hold cleared", flush=True)

    def _update_lane(self) -> None:
        md = self.sm["modelV2"]
        if len(md.laneLines) == 4 and len(md.laneLines[1].x) > 1:
            self.lane_deg, self.lane_src = lane_heading_deg(
                [list(ln.x) for ln in md.laneLines], [list(ln.y) for ln in md.laneLines], list(md.laneLineProbs),
                [list(e.x) for e in md.roadEdges], [list(e.y) for e in md.roadEdges], list(md.roadEdgeStds), x0=EGO_X_M,
                min_prob=self.args.gate_lane_prob)
        else:
            self.lane_deg, self.lane_src = None, "none"

    def _follow_path(self, now: float):
        """循線的路徑：導航線（車頭座標）往自己車道平移（line_y = 開始循線前量到的導航線位置）。沒有新的路線 → None。"""
        rx = self.route_xy
        fresh_route = rx is not None and rx[1] is not None and now - rx[0] <= 0.6
        # 逆向、但導航路線在車後（要迴轉）：在分隔公路的錯誤那一邊，黃線右邊是中央分隔帶、不是我們的車道
        # （2026-11-21 第四十輪：往黃線右邊開 → 開上分隔帶土坡、拖車卡死）→ 不往右移，照導航迴轉
        wrong_carriageway = self.ww_latched and fresh_route and route_is_behind(rx[1])
        if wrong_carriageway and not self.ww_uturn_said:
            self.ww_uturn_said = True
            print("[opbridge] wrong side and the GPS route is behind us (wrong carriageway) -> turning around "
                  "along the route instead of crossing the yellow line", flush=True)
        if self.ww_latched and now - self.ww_t < 1.0 and not wrong_carriageway:
            wp = recovery_path(self.ww_lines)
            if wp is not None:
                return wp
        if not fresh_route:
            return None
        off = -self.line_y
        if self.ww_latched and not wrong_carriageway:
            off -= 2.0  # 逆向、這一張沒看到黃線：導航線（約在路中間）往右 2 m
        if self.turn is not None and self.turn.phase == "manual" and self.turn.side == "right":
            # GTA6 的導航線從玩家位置畫出去、轉角很尖（半徑約 2 m）；pure pursuit 會切轉角內側 1 m 以上 = 右轉壓到路緣
            off += 0.6
        return offset_path(rx[1], off)

    def _start_follow(self, now: float) -> None:
        """開始循線：凍結導航線相對車道的橫向位置（openpilot 保持車道時量的中位數；沒量到 → 沿著線開）。"""
        # GTA6 的導航線從玩家位置畫出去，平常量到的偏移就是 ~0；只有樣本夠多又一致時才用（實測：3 個樣本量出 +4 m，
        # 是迴轉路線的回程那段被當成車旁的線 → 循線往右偏 4 m 開上人行道）
        ys = [y for t, y in self.line_samples if now - t < 8.0]
        ok = len(ys) >= 12 and float(np.median(np.abs(np.asarray(ys) - np.median(ys)))) < 0.6
        self.line_y = float(np.clip(np.median(ys), -3.0, 3.0)) if ok else 0.0
        self.follower.reset()
        self.follower.u = self.out[0]  # 從目前的方向盤接著打，不要跳
        self.follow_lost_t = None
        print(f"[opbridge] route following: GPS line is {self.line_y:+.1f} m from our lane ({len(ys)} samples), "
              f"arrow {self.arrow_deg:+.0f} deg", flush=True)

    def _outer_gap(self, side: str | None) -> float | None:
        """模型看到的：指示那一側的自車車道線到路緣的距離（20 m 處，m）。< 1.8 = 已經在最外側車道。"""
        md = self.sm["modelV2"]
        if side not in ("left", "right") or len(md.laneLines) != 4 or len(md.roadEdges) != 2:
            return None
        i_line, i_edge = (1, 0) if side == "left" else (2, 1)
        if md.laneLineProbs[i_line] < 0.3 or md.roadEdgeStds[i_edge] > 1.0:
            return None
        ln, ed = md.laneLines[i_line], md.roadEdges[i_edge]
        y_line = float(np.interp(20.0, list(ln.x), list(ln.y)))
        y_edge = float(np.interp(20.0, list(ed.x), list(ed.y)))
        return (y_line - y_edge) if side == "left" else (y_edge - y_line)

    def _go_forward(self, now: float, why: str) -> None:
        """路線在車後但在車流裡：不掉頭（K 字迴轉、R3 找到路線後的掉頭都會在車流裡撞車：第九十三、九十五輪），
        改成往前直走 supervisor.go_forward_s。"""
        self.fwd_until = now + self.sup.go_forward_s
        print(f"[opbridge] {why} but we are in traffic -> no turnaround; going straight ahead for "
              f"{self.sup.go_forward_s:g} s "
              "(openpilot takes over at a lane, GTA reroutes)", flush=True)

    def _in_traffic(self, now: float) -> bool:
        """在馬路的車流裡：openpilot 20 s 內還在開，或近處有別的車（3 s 內）而且 5 s 內看得到車道線。
        停車場裡旁邊都是停著的車、沒有車道線 → 不算（開跑時車頭朝錯方向要能 K 字迴轉出來）。"""
        return now - self.engaged_t < self.sup.traffic_after_engaged_s or (now - self.traffic_t < 3.0 and now - self.lane_seen_t < 5.0)

    def _route_probe(self, now: float, v: float) -> bool:
        """停著、沒接合、看不到導航線超過 6 s（但 3 分鐘內看過 = 有目的地）：路線多半在車後——小地圖只畫箭頭後方幾公尺。
        按住 R3 往後看：小地圖跟著鏡頭轉，導航線出現，照箭頭角（~180°）換回車身座標 → 在後方就往那一側倒車掉頭
        （StuckRecovery.trigger_turnaround，有後方檢查）。回傳 True = 這個 tick 在探測（已經送出 R3）。
        2026-11-21 第四十三輪：掉頭脫困後路線跑到車後，看不到車道也看不到路線，停在原地沒有任何動作。"""
        wait_s, look_s, cool_s = 6.0, 2.5, 12.0
        if self.probe_phase == "look":
            self.cam_reset_t = now  # 往後看時不要觸發「鏡頭偏了 → R3 重設」
            a, rx = self.arrow, self.route_xy
            # 同一張小地圖的箭頭已確認轉到車後（> 120°）、路線也是從那一張算的（照那個箭頭角轉回車身座標）
            if (a is not None and a[1] is not None and abs(a[1]) > 120.0 and rx is not None and rx[1] is not None
                    and rx[0] == a[0] and a[0] > self.probe_t + 0.3):
                y = route_side(rx[1])
                self.probe_phase, self.probe_last_t = "", now
                if y is not None and self._in_traffic(now):
                    # 第九十五輪：路口中間 R3 找到後方的路線 → 當場掉頭 → 被直行的跑車撞上、司機下車打人
                    self._go_forward(now, f"GPS route found behind us ({'left' if y > -0.5 else 'right'})")
                elif y is not None:
                    side = "left" if y > -0.5 else "right"  # 正後方 → 往左迴轉
                    if self.recovery.trigger_turnaround(now, 0.05 if side == "left" else -0.05):
                        print(f"[opbridge] GPS route found behind us ({side}) -> turning around", flush=True)
                return False
            if now - self.probe_t > look_s:
                self.probe_phase, self.probe_last_t = "", now
                print("[opbridge] no GPS route behind us either", flush=True)
                return False
            self.sender.send(Pad(buttons=BTN_R3), CMD_AUTOPILOT)
            return True
        has_dest = now - self.route_seen_t < self.sup.route_memory_s or now - self.dest_seen_t < 10.0
        if (v < 0.5 and not self.recovery.active and (self.turn is None or not self.turn.manual)
                and now - self.route_seen_t > wait_s and has_dest and now - self.probe_last_t > cool_s
                and now - self.last_active_t > 5.0 and now - self.t_run0 > wait_s):
            self.probe_starts = [t for t in self.probe_starts if now - t < 180.0]
            if len(self.probe_starts) < 6:
                self.probe_starts.append(now)
                self.probe_phase, self.probe_t = "look", now
                self.cam_reset_t = now
                seen = now - self.route_seen_t
                print(f"[opbridge] no GPS route in view ({'for %.0f s' % seen if seen < 1e5 else 'since the start'}) "
                      "-> looking back (R3) for it", flush=True)
                self.sender.send(Pad(buttons=BTN_R3), CMD_AUTOPILOT)
                return True
        return False
