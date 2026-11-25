"""每個控制週期的決策：openpilot／循線／脫困／AEB → 搖桿與扳機。

從 opbridge/run.py 拆出來的 GTA6Bridge 的一部分：self 是 GTA6Bridge，狀態都在 GTA6Bridge.__init__ 建立。
"""

from __future__ import annotations

import time
from opgta6.protocol import BTN_R3, CMD_AUTOPILOT, Pad, stick_from_float, trigger_from_float
from opbridge.turnassist import (route_is_behind, route_side)


class DriveMixin:
    def _drive(self, active: bool, v: float, now: float, fresh: bool) -> None:
        if self.turn is not None and self.turn.manual:
            # 轉接層循導航線開（opbridge/turnassist.py RouteFollower）：路口轉彎、轉完到 openpilot 看得到車道之前、
            # 停在看不到車道的地方。AEB 照樣有效（路口常有行人）；卡住 → 同一套倒車脫困
            # 延遲補償用的偏航率（左正）：偏航補償開著時虛擬相機跟著車頭轉 → 相機里程計量到的就是車子的偏航率
            yr = self.vc_vy[1] if self.vc_vy is not None else None
            st_, thr_, brk_ = self.follower.step(now, self._follow_path(now), v, yaw_rate=yr)
            self.path_curv = -self.follower.kappa  # 循線的曲率（左正 → 右正），AEB 走廊用
            if self.follower.info.get("lost"):
                self.follow_lost_t = self.follow_lost_t or now
                if now - self.follow_lost_t > self.sup.route_lost_s:
                    self.turn.cancel(now, f"GPS route lost for {self.sup.route_lost_s:g} s while following it")
                    print(f"[opbridge] GPS turn: {self.turn.last_event}", flush=True)
            else:
                self.follow_lost_t = None
            # 鏡頭偏離車後 > 60°：小地圖路線是用偏掉的箭頭角轉回來的、AEB 的自車遮罩也對不上（2026-11-21 第六十九輪：
            # 把自己的貨箱當成 1.7 m 的障礙物煞了 15 s、又觸發「繞開停著的障礙物」倒車）→ 先停住，R3 把鏡頭拉回來再走。
            # 停住時不踩 L2（停著踩 L2 = 倒車）
            # 35–60° 照開：低速急轉時追尾鏡頭本來就會落後這麼多，路線已經用箭頭角轉回車身座標了；R3 重設還是在 35° 觸發
            # （第七十一到七十三輪：循線時鏡頭偏 > 35° 占 9–13%，其中 35–100° 只占 2–4%，其餘是倒車往後看之後）
            if self._cam_misaligned(now, 60.0):
                thr_, brk_ = 0.0, (0.3 if v > 0.8 else 0.0)
            aeb_mode = self.aeb.update(now, v) if self.aeb is not None else ""
            want_go = thr_ > 0.0
            if aeb_mode:
                thr_, brk_ = self.aeb.pedals(thr_, brk_, v)
            # 循線時被 AEB 擋在原地（前面是停著的車、廂型車）：等 15 s 還在 → 倒車往路線那一側繞開
            # （openpilot 開的時候不這樣做：塞車時前車會走）
            if aeb_mode == "brake":
                self.aeb_brake_t = now
            # 2 s 的記憶：偵測時有時無，計時不能一斷就歸零
            if (aeb_mode or now - self.aeb_brake_t < 2.0) and want_go and v < 0.3:
                self.aeb_block_t = self.aeb_block_t or now
            else:
                self.aeb_block_t = None
            rec = None
            # 路線在車後（要迴轉）而且車子慢：K 字迴轉（倒車打滿 → 往前打滿），不要往前打滿繞一大圈衝出路面
            # （2026-11-21 第五十四輪：曳引車在雙線道上這樣掉頭，開下路肩卡進石頭堆）。一分鐘最多 5 次
            fp = self._follow_path(now)
            # 鏡頭要在車後、R3 重設後 1.5 s 鏡頭已經甩回來：鏡頭偏很多時小地圖的轉角和箭頭角對不上 → 路線看起來在後面
            # （2026-11-21 第六十六輪：鏡頭偏 131° → R3 重設 → 馬上「路線在後面」K 字迴轉，倒進船架）
            cam_ok = not self._cam_misaligned(now, self.sup.cam_reset_deg_driving) and now - self.cam_reset_t > self.sup.cam_settle_s
            behind = fp is not None and route_is_behind(fp) and v < 3.0 and cam_ok
            self.behind_since = (self.behind_since or now) if behind else None
            self.kturn_ts = [x for x in self.kturn_ts if now - x < self.sup.kturn_window_s]
            # 車流裡不 K 字迴轉（第九十三輪：吊橋上排隊、導航改道 → 路線在車後 → 倒車撞上旁邊的廂型車 → 司機下車打人）：
            # 在車流裡（_in_traffic）→ 不掉頭，往前直走 12 s（_go_forward），看到車道 openpilot 接手、GTA 重新規劃
            in_traffic = self._in_traffic(now)
            if behind and in_traffic and not self.recovery.active and now >= self.fwd_until:
                self._go_forward(now, "GPS route is behind us")
            if now < self.fwd_until and not self.recovery.active:
                # 往前直走、慢慢開（AEB 照樣管）：看到車道 openpilot 就接手，GTA 也會重新規劃路線
                st_ = 0.0
                thr_, brk_ = (0.25, 0.0) if v < 4.0 else (0.0, 0.2 if v > 6.0 else 0.0)
                if aeb_mode:
                    thr_, brk_ = self.aeb.pedals(thr_, brk_, v)
            if (fresh and self.behind_since is not None and now - self.behind_since > self.sup.route_behind_s and not self.recovery.active
                    and len(self.kturn_ts) < self.sup.kturn_max and not in_traffic):
                y = route_side(fp)
                side = 0.05 if (y is None or y > -0.5) else -0.05  # 正後方 → 往左迴轉
                if self.recovery.trigger_turnaround(now, side):
                    self.kturn_ts.append(now)
                    self.behind_since = None
                    print(f"[opbridge] GPS route is behind us -> K-turn ({'left' if side > 0 else 'right'})", flush=True)
            # 15 s：路口排隊的前車會走；實測 2.5 s 就倒車，在車流裡把車倒歪、越弄越亂
            # 剛因為「openpilot 被停著的障礙物擋住 25 s」交過來：3 s 就繞（2026-11-21 使用者的輔助駕駛：高架橋下的空地，
            # 25 s + 15 s 才開始倒車）
            block_wait = self.sup.parked_wait_handoff_s if self.parked_ho.keep_route(now) else self.sup.parked_wait_s
            if fresh and self.aeb_block_t is not None and now - self.aeb_block_t > block_wait and not self.recovery.active:
                self.aeb_block_t = None
                side = self.follower.kappa or (0.01 if self.out[0] < 0 else -0.01)
                ob = self.aeb.obs if self.aeb is not None else None
                if ob is not None and now - self.aeb.obs_t < 2.0:
                    # 往障礙物的另一邊繞：障礙物框中心在畫面右邊 → 往左（2026-11-22：違停廂型車擋住右半邊車道）
                    cx = 0.5 * (ob.box[0] + ob.box[2])
                    if abs(cx - 0.5) > 0.03:
                        side = 0.01 if cx > 0.5 else -0.01
                if self.recovery.trigger_turnaround(now, side):
                    print(f"[opbridge] route following blocked by a parked obstacle -> reversing around it "
                          f"(then {'left' if side > 0 else 'right'})", flush=True)
            if fresh:
                rec = self.recovery.update(now, engaged=True, throttle_cmd=0.0 if aeb_mode else thr_,
                                           v_est=max(v, self.v_abs), k_target=self.follower.kappa, rear=self._rear_obs(),
                                           side_hint=self._stuck_side(now))
                self._note_rear_abort()
            if rec is not None:
                self.rec_phase = rec.phase
                self.path_curv = 0.0  # 往後看時的 AEB 走廊：倒車路徑不是循線的曲率
                if rec.give_up:
                    self.gave_up_until = now + self.sup.give_up_pause_s
                    self.turn.cancel(now, "stuck while following the GPS route")
                    print(f"[opbridge] stuck recovery gave up while following the route -> stop for "
                          f"{self.sup.give_up_pause_s:g} s", flush=True)
                self.follower.reset()
                self.out = (rec.steer, rec.throttle, rec.brake)
                if self.sender is not None:
                    self.sender.send(Pad(buttons=rec.buttons, lx=stick_from_float(rec.steer), r2=trigger_from_float(rec.throttle),
                                         l2=trigger_from_float(rec.brake)), CMD_AUTOPILOT)
                return
            self.rec_phase = ""
            self._learn_steering(now, st_, yr, v)
            self.mapper.reset()
            self.mapper.u_prev = st_  # 交回 openpilot 時方向盤從這裡接著轉
            self.speed_tracker.reset()
            self.out = (st_, thr_, brk_)
            self.driving = self.sender is not None
            # 循線中鏡頭偏到側面／後面（> 35°）：馬上點 R3 讓鏡頭回到車後。倒車脫困按住 R3 之後，GTA 的鏡頭會一直
            # 停在往後看，小地圖跟著反轉 → 路線跑到箭頭後面看不到 → 4 s 後放棄循線（2026-11-21 第五十輪，一直重複）。
            # 只在停下來時重設（_drive 的未接合分支）來不及
            if self._cam_misaligned(now, self.sup.cam_reset_deg_driving) and now - self.cam_reset_t > self.sup.cam_reset_every_s:
                self.cam_reset_t = now
                print(f"[opbridge] camera is {self.arrow[1]:+.0f} deg off while following the route -> R3 camera reset",
                      flush=True)
            r3 = BTN_R3 if now - self.cam_reset_t < self.sup.cam_reset_press_s else 0
            if self.sender is not None:
                self.sender.send(Pad(buttons=r3, lx=stick_from_float(st_), r2=trigger_from_float(thr_),
                                     l2=trigger_from_float(brk_)), CMD_AUTOPILOT)
            return
        act = self.car.sm["carControl"].actuators
        accel, curv = float(act.accel), float(act.curvature)
        self.path_curv = curv if active else 0.0  # AEB 走廊用（右正）；循線時在上面設成循線的曲率
        thr = brk = steer = 0.0
        if active:
            # 低速橫向閘門（--lat-min-speed，預設 6 m/s）平常擋掉低速時曲率雜訊造成的亂甩；但路口轉彎就是在
            # 10–20 km/h 發生 → 導航轉彎進行中降到 1.5 m/s（2026-11-20 實測：openpilot 要右轉 +0.029，方向盤被歸零、直直穿過路口）
            turning = self.turn is not None and self.turn.phase == "turn"
            self.mapper.cfg.lat_min_speed = min(self.args.lat_min_speed, 1.5) if turning else self.args.lat_min_speed
            self.mapper.cfg.lat_blend_mps = 1.0 if turning else 2.0
            ga = self.gain_adapt
            if ga is not None:
                if self.gain_adapt_reset:
                    self.gain_adapt_reset = False
                    self.gain_adapt_said = None
                    ga.reset()  # 換車
                self.mapper.gain_scale = ga.scale(v)
            steer = self.mapper.steer(curv, v, 0.01)
            if ga is not None and fresh and self.vc_vy is not None and v >= self.mapper.cfg.lat_min_speed \
                    and abs(steer) < 0.95 * self.mapper.cfg.stick_max:
                ga.add(now, curv, self.vc_vy[1], v)
                if ga.update(now):
                    sc = [round(x, 2) for x in ga.scales]
                    if self.gain_adapt_said is None or max(abs(a - b) for a, b in zip(sc, self.gain_adapt_said)) >= 0.05:
                        self.gain_adapt_said = sc
                        print(f"[opbridge] steering gain of this vehicle (actual / table, by speed band): {sc} "
                              f"(estimates {ga.last_est})", flush=True)
            lp = self.sm["longitudinalPlan"]
            if len(lp.speeds) >= 2 and self.sm.alive["longitudinalPlan"]:
                # 追 openpilot 計畫的車速（跟車、巡航），不用它替真車調的 longcontrol 加速度
                a_plan = float(lp.aTarget)
                if self.gas_override:
                    self.speed_tracker.reset()  # 駕駛在加速：參考車速從放開那一刻的車速重新開始（積分保留）
                # 沒有標線：限速（比上限快就溫和減速）。只看得到路緣（土路、田間小路、停車場）也算：模型在土路上會看到
                # 「路緣」→ 以前當成有車道、照巡航 50 km/h 開（2026-11-20 第十八輪：導航走田間小路，openpilot 28 km/h 開進菜園）
                no_lines = now - self.lane_seen_t > self.sup.no_lines_s
                if self.unmarked or no_lines:
                    a_plan = min(a_plan, max(-1.5, 0.5 * (self.args.unmarked_kph / 3.6 - v)))
                thr, brk = self.speed_tracker.step(float(lp.speeds[0]), a_plan, v, 0.01)
                self.v_tgt = self.speed_tracker.v_ref or 0.0
                accel = a_plan
            else:
                thr, brk = self.mapper.pedals(accel, v)
        aeb_mode = ""
        if self.aeb is not None:
            lo = self.sm["radarState"].leadOne
            op_lead = float(lo.dRel) if lo.present else None
            aeb_mode = self.aeb.update(now, v, op_lead) if (active and not self.recovery.active) else ""
            if aeb_mode:
                thr, brk = self.aeb.pedals(thr, brk, v)
        # 卡住偵測用「openpilot 想加速」而不是油門大小（前饋油門刻意給得很小）
        intent = max(thr, self.recovery.cfg.stuck_throttle) if (active and accel > 0.5) else (thr if active else 0.0)
        if aeb_mode or (active and self.speed_tracker.launching):
            intent = 0.0  # 起步油門還在往上加：車還沒動不算卡住
        rec = None
        if fresh and (active or self.recovery.active):
            rec = self.recovery.update(now, engaged=True, throttle_cmd=intent, v_est=max(v, self.v_abs), k_target=-curv,
                                       rear=self._rear_obs(), side_hint=self._stuck_side(now))
            self._note_rear_abort()
        elif self.recovery.active:
            self.recovery.reset()  # 沒畫面／過場：中止脫困
        if rec is not None:
            self.rec_phase = rec.phase
            self.path_curv = 0.0  # 往後看時的 AEB 走廊：倒車路徑不是 openpilot 的曲率
            if rec.give_up:
                self.gave_up_until = now + self.sup.give_up_pause_s
                rc = self.recovery.cfg
                print(f"[opbridge] stuck recovery gave up ({rc.max_attempts} attempts in {rc.window_s:g} s) -> "
                      f"disengaged for {self.sup.give_up_pause_s:g} s", flush=True)
            self.mapper.reset()
            self.out = (rec.steer, rec.throttle, rec.brake)
            if self.sender is not None:
                self.sender.send(Pad(buttons=rec.buttons, lx=stick_from_float(rec.steer), r2=trigger_from_float(rec.throttle),
                                     l2=trigger_from_float(rec.brake)), CMD_AUTOPILOT)
            return
        self.rec_phase = ""
        self.driving = bool(active and self.sender is not None)
        if active:
            self.out = (steer, thr, brk)
            if self.sender is not None:
                self.sender.send(Pad(lx=stick_from_float(steer), r2=trigger_from_float(thr), l2=trigger_from_float(brk)),
                                 CMD_AUTOPILOT)
        else:
            self.mapper.reset()
            self.speed_tracker.reset()
            self.out = (0.0, 0.0, 0.0)
            ours = (self.sender is not None and self.args.engage and (self.arm_sw is None or self.arm_sw.armed)
                    and now >= self.gave_up_until and not self.on_foot)
            if ours and now < self.stop_until and v > 0.8:
                # 開著時因為看不到車道（或鏡頭不在車後）而解除、也沒有導航線可循：煞停（不要讓車滑行）。
                # 只在解除後幾秒內：之後的「車速」可能是光流誤判，靜止時踩 L2 = 倒車。
                # 方向：沿用解除前的方向、慢慢回正（彎道上直接放開會直直衝出去）
                steer = self.stop_steer
                self.stop_steer *= 0.97
                self.out = (steer, 0.0, 0.35)
                self.sender.send(Pad(lx=stick_from_float(steer), l2=trigger_from_float(0.35)), CMD_AUTOPILOT)
            elif ours and self._route_probe(now, v):
                pass  # 按住 R3 往後看、找導航線（_route_probe 自己送指令）
            # 鏡頭偏 > 25°，或偏 > 12°（接合閘門的門檻）擋住接合超過 3 s：R3 重設。以前只看 25°：
            # 偏 12–25° 時接合被擋住、又不重設 → 兩邊都不動（2026-11-20 第二十輪：偏 24° 停了 2 分鐘）
            elif ours and v < 1.5 and now - self.cam_reset_t > self.sup.cam_reset_every_stopped_s and (
                    self._cam_misaligned(now, self.sup.cam_reset_deg_stopped)
                    or (self._cam_misaligned(now, self.sup.cam_gate_deg) and self.engage_block == "Camera not behind the car"
                        and now - self.gate_block_since > self.sup.cam_gate_reset_s)):
                # 鏡頭被甩到側面／後面（倒車脫困、碰撞後）：按住 R3 0.4 s 再放開，GTA 的追尾鏡頭會跳回車後
                self.cam_reset_t = now
                print(f"[opbridge] camera is {self.arrow[1]:+.0f} deg off the car -> R3 camera reset", flush=True)
                self.sender.send(Pad(buttons=BTN_R3), CMD_AUTOPILOT)
            elif ours and now - self.cam_reset_t < self.sup.cam_reset_press_s:
                self.sender.send(Pad(buttons=BTN_R3), CMD_AUTOPILOT)  # 按住 0.4 s
            elif self.sender is not None:
                self.sender.send(Pad(), 0)  # 不輸出：玩家（或 rpbridge 的中立）接手

    def _park(self) -> None:
        """結束前把車煞停在原地，不要放手讓它滑走（2026-11-20：測試時間到就放手，車子滑上路肩草地，下一輪 openpilot
        從草地出發、沿著草地開上山坡）。只在我們正在開車時做：駕駛自己在開（輔助駕駛待命）時不會去煞他的車。"""
        if self.sender is None or not self.args.drive or not self.driving or self.v_abs < 1.0:
            return
        steer = float(self.out[0])
        t_end = time.monotonic() + min(5.0, 0.8 + self.v_abs / 3.0)
        while time.monotonic() < t_end and self.v_abs >= 0.5:
            steer *= 0.9  # 方向盤慢慢回正
            self.sender.send(Pad(lx=stick_from_float(steer), l2=trigger_from_float(0.6)), CMD_AUTOPILOT)
            time.sleep(0.05)
        print(f"[opbridge] parked before exit (speed {self.v_abs * 3.6:.0f} km/h)", flush=True)
