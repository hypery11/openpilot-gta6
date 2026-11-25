"""接合判斷：現在能不能把車交給 openpilot（俯角校正中、鏡頭不在車後、看不到車道…）。

從 opbridge/run.py 拆出來的 GTA6Bridge 的一部分：self 是 GTA6Bridge，狀態都在 GTA6Bridge.__init__ 建立。
"""

from __future__ import annotations



class GatesMixin:
    def _pitch_block(self, now: float) -> bool:
        """虛擬相機的俯角還沒確認：看得到車道線時，至少要有一個 2 s 窗口量到「路面是平的」才接合。
        看不到車道線（沒有樣本）時 4 s 後放行，交給其他閘門。"""
        ap = self.ap
        if ap is None or not self.args.vcam_autopitch or ap.state == "converged":
            return False
        if ap.first_t is not None and now - ap.first_t > 30.0:
            if not ap.gave_up:
                ap.gave_up = True
                print(f"[opbridge] pitch calibration did not settle in 30 s (at {self.packer.src_pitch_deg:.2f} deg); "
                      "engaging anyway, it keeps correcting while driving", flush=True)
            return False
        if ap.state == "correcting":
            return now - ap.step_t < 4.0
        return bool(ap.slopes) and now - ap.t0 < 6.0

    def _engage_block(self, now: float) -> str:
        """還沒接合時：為什麼現在不該接手（空字串 = 可以）。只擋接合，開著的時候不會因此解除。"""
        if self._pitch_block(now):
            return "Calibrating camera pitch"  # 不受 --engage-gate 影響：俯角錯 3° 時一開動模型就看不到車道線
        if self._cam_misaligned(now, self.sup.cam_gate_deg):
            # 鏡頭不在車後（倒車脫困按住 R3 往後看之後、鏡頭被甩開）：openpilot 看到的是側面或後面的路。
            # 實測 2026-11-20：鏡頭朝後時接手，看著後方畫面開了 2–3 s 就衝進草地
            return "Camera not behind the car"
        if self.args.engage_gate == "off":
            return ""
        if self.lane_deg is None:
            return "No lane ahead"
        if abs(self.lane_deg) > self.args.gate_lane_deg:
            return f"Not aligned with lane ({self.lane_deg:+.0f} deg)"
        if self.route_deg is not None and now - self.route_t < 2.0 and abs(self.route_deg) > self.args.gate_route_deg:
            # 路線在車後（要迴轉）但在車流裡：照車道往前開，GTA 會自己重新規劃（人錯過路口也是這樣）；
            # 擋住接合的話只剩循線 K 字迴轉，在車流裡會撞車（第九十三輪吊橋）
            if not (abs(self.route_deg) > 100.0 and self._in_traffic(now)):
                return f"Route is {self.route_deg:+.0f} deg off"
        return ""

    def _cam_misaligned(self, now: float, deg: float) -> bool:
        """小地圖箭頭角（車頭相對鏡頭）超過 deg：鏡頭沒在車後。箭頭讀不到（選單、過場）不算。"""
        a = self.arrow
        return a is not None and a[1] is not None and now - a[0] < 1.0 and abs(a[1]) > deg

    def _engage_block_stable(self, now: float) -> str:
        """條件要連續成立 0.6 s 才放行（車道機率偶爾跳一下不算；例如被 NPC 拖下車的那一刻）。"""
        why = self._engage_block(now)
        if why != self.gate_block_why:
            self.gate_block_why, self.gate_block_since = why, now  # 同一個原因擋了多久（R3 重設用）
        if why:
            self.gate_ok_since = None
            return why
        if self.gate_ok_since is None:
            self.gate_ok_since = now
        return "" if now - self.gate_ok_since >= 0.6 else "Waiting for a stable lane"
