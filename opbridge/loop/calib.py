"""線上校正：虛擬相機俯角（模型看到的路面坡度）、轉向延遲與增益辨識。

從 opbridge/run.py 拆出來的 GTA6Bridge 的一部分：self 是 GTA6Bridge，狀態都在 GTA6Bridge.__init__ 建立。
"""

from __future__ import annotations

import math
import numpy as np
from opbridge.steerid import SteerId


class CalibMixin:
    def _lane_slope_deg(self, min_prob: float = 0.3) -> float | None:
        """模型看到的自車車道在 10→30 m 的坡度（度）；兩條車道線信心都夠才算，否則 None。"""
        md = self.sm["modelV2"]
        if len(md.laneLines) != 4 or len(md.laneLineProbs) != 4 or min(md.laneLineProbs[1], md.laneLineProbs[2]) < min_prob:
            return None
        z = [float(np.mean([np.interp(xq, list(md.laneLines[i].x), list(md.laneLines[i].z)) for i in (1, 2)]))
             for xq in (10.0, 30.0)]
        return math.degrees(math.atan2(z[1] - z[0], 20.0))

    def _autopitch(self, co, v: float, yaw: float, now: float) -> None:
        """虛擬相機的線上俯角校正（opbridge/autopitch.py）：模型看到的路面坡度歸零。

        取樣條件（這裡判斷）：直線（|偏航率| ≤ 0.05）、兩條車道線信心夠，而且畫面真的是「車後的追尾鏡頭」：
        人在車上（不是走路、YOLO 2 s 內在正中央看到自己的車）、小地圖箭頭沒說鏡頭轉開（> 10°）、不在倒車脫困。
        不成立就丟掉累積到一半的窗口（2026-11-20：走路、坐公車時照樣在修，6.5° 修到 14° 卡住，詳見 autopitch.py）。
        重新上車 → 回到起始俯角重新校正。里程計殘差（ap_res）只記錄，不拿來修。
        俯角錯 3° 時一開動模型就看不到車道線（模擬器），所以修正中先不接合（_pitch_block）。
        """
        if self.ap is None or self.rec_phase:
            return
        if self.ap_reset_why is not None and self._autopitch_reset(now, self.ap_reset_why):
            self.ap_reset_why = None
        if now < self.ap_skip_until:
            return
        tr = co.trans
        if v is not None and v >= 8.0 and abs(yaw) <= 0.05 and tr[0] >= 5.0:
            cal = self.sm["extrinsicsCalibration"].rpyCalib
            total = -math.atan2(float(tr[2]), float(tr[0])) + (float(cal[1]) if len(cal) == 3 else 0.0)
            self.ap_res, self.ap_res_t = math.degrees(total), now  # 記錄用（比較用，不拿來修）
        if not self.args.vcam_autopitch or v is None or abs(yaw) > 0.05:
            return
        if not self._chase_view(now):
            self.ap.drop()
            return
        slope = self._lane_slope_deg()
        if slope is None:
            return
        old = self.packer.src_pitch_deg
        new = self.ap.add(now, slope, v < 1.0, old)
        if new is not None and self.packer.set_src_pitch(new):
            self.ap_skip_until = now + 1.0  # 舊表做出來的影格、模型的時間記憶都要一點時間換掉
            self.flow_pitch_pending = new  # 光流測速用同一支鏡頭：俯角錯 1° 車速就差 10–20%
            print(f"[opbridge] virtual camera: chase-cam pitch {old:.2f} -> {new:.2f} deg "
                  f"(model road slope {self.ap.last_slope:+.2f} deg)"
                  + (f"; at the calibration limit {self.ap.lo:.1f}-{self.ap.hi:.1f} deg" if self.ap.at_limit else ""),
                  flush=True)

    def _autopitch_reset(self, now: float, why: str) -> bool:
        """俯角回到起始值、重新校正（換車）。表還在重建中 → False（下次再試）。"""
        p0 = self.ap.p0
        if abs(self.packer.src_pitch_deg - p0) > 0.01:
            if not self.packer.set_src_pitch(p0):
                return False
            self.ap_skip_until = now + 1.0
            self.flow_pitch_pending = p0
        self.ap.reset()
        print(f"[opbridge] virtual camera: chase-cam pitch reset to {p0:.2f} deg ({why}); recalibrating", flush=True)
        return True

    def _learn_steering(self, now: float, st: float, yaw_rate: float | None, v: float) -> None:
        """循線送出的搖桿 + 量到的偏航率 → 線上辨識這台車的轉向延遲、增益，套到循線（opbridge/steerid.py）。"""
        if self.steer_id_reset:
            self.steer_id_reset = False
            self.steer_id = SteerId(self.settings["steer_id"])
            self.steer_id_said = None
            # 換車：線上學到的延遲／增益回到設定檔（或程式碼預設）的值
            self.follower.cfg.predict_s = self.settings.configured("follow", "predict_s")
            self.follower.cfg.plant_gain = self.settings.configured("follow", "plant_gain")
        sid = self.steer_id
        sid.add(now, self.follower.effect(st), yaw_rate, v)
        if not sid.update(now) or sid.lag is None:
            return
        self.follower.cfg.predict_s, self.follower.cfg.plant_gain = sid.lag, sid.gain
        said = self.steer_id_said
        if said is None or abs(sid.lag - said[0]) > 0.15 or abs(sid.gain - said[1]) > 0.1 * said[1]:
            self.steer_id_said = (sid.lag, sid.gain)
            print(f"[opbridge] steering response of this vehicle: delay {sid.lag:.2f} s, gain {sid.gain:.2f} "
                  f"(corr {sid.corr:.2f}, learned while following the route)", flush=True)
