"""卡住脫困：前進時撞到東西卡住（給油但車速 ≈ 0）→ 煞停 → 按住 R3（往後看）倒車 → 停 → 直線往前推一下 → 交回一般控制。

後方 AEB：煞停時就按住 R3，鏡頭轉到車尾；呼叫端把「往後看」畫面裡倒車路徑上最近的障礙物傳進來（rear），
後面有人／車就先不倒（等它離開，最多 rear_wait_s），倒車中冒出來就踩 R2 止退。

倒車時方向盤反打：路徑在左（目標曲率 > 0）就往右打，倒車會讓車頭往左轉、對準路徑；路徑在右則相反。
倒車時 GTA 的鏡頭會轉向車尾（按住 R3 立刻轉），之後往前開時鏡頭才會轉回來 → 最後的「往前推」階段
讓追尾鏡頭先回到車後，感知（小地圖、openpilot）才看得懂。

R3 是按鈕：rpbridge 要用 --allow-buttons 開放 R3（0x0800）才會真的送出；沒開放時一樣會倒車，只是鏡頭不會立刻轉。
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from ..protocol import BTN_R3


@dataclass
class RecoveryConfig:
    enabled: bool = True
    stuck_throttle: float = 0.25  # 油門至少這麼大
    stuck_speed_mps: float = 0.6  # 車速低於這個值
    stuck_time_s: float = 1.5  # 持續這麼久 → 判定卡住
    # 中間斷一下（油門短暫放開）不算解除：openpilot 卡住時油門會每隔 1–2 s 放一下（模型時而要求 −0.5），
    # 以前一放就重新計時 → 2026-11-20 在河邊石堆前給油 12 s 都沒觸發脫困，最後開進河裡
    stuck_gap_s: float = 1.0
    # 重車起步慢不是卡住：最近 stuck_rising_s 秒車速還增加了 stuck_rising_dv → 在加速，先不判定（最多寬限到 stuck_max_s）。
    # 2026-11-21 第六十六輪：廂型貨車在停車場以 0.26 油門起步，1.5 s 只到 0.39 m/s → 被當成卡住、倒車撞進船架
    stuck_rising_dv: float = 0.1
    stuck_rising_s: float = 1.0
    stuck_max_s: float = 4.0
    # 斷斷續續地推：openpilot 的計畫在 +2 和 −0.5 m/s² 之間每秒來回跳（前方幾公尺有個時有時無的「前車」），每次放開油門
    # 超過 stuck_gap_s 連續計時就歸零 → 2026-11-21 第七十二輪推了 33 s 才脫困。累計「給油卻沒動」的時間，
    # 車子真的動起來（≥ stuck_speed_mps 持續 stuck_moving_s）才歸零
    stuck_accum_s: float = 3.0
    stuck_moving_s: float = 0.5
    stop_s: float = 0.6  # 1. 煞停
    stop_brake: float = 0.5
    still_v: float = 0.5  # m/s：低於這個算停住（煞停階段不踩 L2）
    reverse_s: float = 3.0  # 2. 倒車（GTA：停住後踩 L2 = 倒車）
    reverse_l2: float = 0.8
    reverse_steer: float = 0.6  # 倒車方向盤量
    reverse_steer_min_k: float = 0.003  # |目標曲率| 小於此值（路徑幾乎筆直）→ 左右交替繞（第一次車頭往左）
    reverse_blocked_s: float = 1.0  # 倒車超過這麼久車速仍 ≈ 0 → 後面也被擋住，提早結束倒車
    look_back: bool = True  # 倒車時按住 R3（往後看）；煞停階段就開始按，倒車前鏡頭已經轉到車尾
    # 後方 AEB：倒車前、倒車中用「往後看」的畫面（呼叫端傳 rear = 後方最近障礙物）擋住倒車。
    # 2026-11-21 第三十七輪：鋸木廠裡主動掉頭倒車 3 s，看不到後面 → 撞到工人 → 一星通緝、被拖下車
    rear_check: bool = True
    # 按下 R3 後這麼久的偵測才是後方畫面。2026-11-21 實測（小地圖箭頭轉過 90° 的時間）：0.7–0.85 s。
    # 呼叫端知道鏡頭何時真的轉過去（rear 的第三個值）就用那個；不知道才用這個時間
    look_settle_s: float = 1.0
    rear_gap_m: float = 2.5  # 車尾到障礙物不到這麼遠就不倒（倒車中 → 止退）
    rear_ttc_s: float = 1.2  # 或不到「車速 × 這個」
    rear_obs_wait_s: float = 1.0  # 煞停結束還沒有後方畫面的偵測：最多多等這麼久
    rear_wait_s: float = 3.0  # 倒車前後面有人／車：等它離開；還在就放棄這一次（交回一般控制）
    rear_stop_s: float = 0.35  # 倒車中發現後方障礙：踩 R2 止退
    rear_stop_r2: float = 0.5
    coast_s: float = 0.8  # 3. 放開滑停
    # 滑停時再點一下 R3：倒車時按住 R3 往後看，放開之後 GTA 的鏡頭會一直停在往後看（停著不會自己轉回來）；
    # 再點一下約 1 s 後才跳回車後。2026-11-21 實測（第六十九輪後的手動實驗）：沒點的話往前推、接著循線時
    # 鏡頭都還朝後 → 小地圖路線是反的、AEB 把自己的貨箱當成 1.7 m 的障礙物
    cam_reset_gap_s: float = 0.15  # 先放開這麼久（GTA 要看到放開，才會把下一次當成新的按鍵）
    cam_reset_s: float = 0.4
    forward_s: float = 1.5  # 4. 往前推（讓追尾鏡頭轉回車後），方向盤順著倒車時的那一側繼續繞
    forward_r2: float = 0.3
    forward_steer: float = 0.35
    max_attempts: int = 3  # window_s 內最多嘗試幾次，超過就放棄（解除）
    window_s: float = 30.0
    # 同一個 window_s 內重試要加大動作：(倒車時間 ×, 倒車方向 ×, 往前時間 ×, 往前方向 ×)，方向上限 0.95。
    # 第二次沿同一側（換邊會把第一次轉開的車頭又轉回原方向）；第三次換另一側。
    # 2026-11-22 離線統計 11-21/22 實機 316 次脫困：134 次倒了約 3.3 m、往前不到 3 m 又卡住，
    # 105 起卡住裡有 20 起連試 5 次都沒脫困 —— 每次動作都一樣大、筆直時還左右交替，車頭回到原方向又撞上同一個東西
    escalate: tuple = ((1.0, 1.0, 1.0, 1.0), (1.5, 1.45, 1.5, 1.8), (1.5, 1.6, 1.7, 2.3))
    # 主動掉頭（K 字迴轉）：倒車、往前都打滿，往前那段也長一點。路線在車後時用：往前打滿迴轉在窄路上會衝出路面
    # （2026-11-21 第五十四輪：曳引車在雙線道上往前打滿掉頭 → 開下路肩、卡進樹叢和石頭）
    turnaround_steer: float = 0.95
    turnaround_forward_s: float = 2.0
    turnaround_forward_r2: float = 0.3


@dataclass
class RecoveryOutput:
    phase: str
    steer: float = 0.0  # + = 右
    throttle: float = 0.0
    brake: float = 0.0  # L2（倒車階段 = 倒車油門）
    buttons: int = 0
    give_up: bool = False


class StuckRecovery:
    def __init__(self, cfg: RecoveryConfig | None = None) -> None:
        self.cfg = cfg or RecoveryConfig()
        self.reset()

    def reset(self) -> None:
        self.phase = "idle"
        self.t_phase = 0.0
        self.stuck_since: float | None = None
        self.v_hist: list[tuple[float, float]] = []  # 一般控制時最近的車速（判斷是不是還在加速）
        self.push_accum = 0.0  # 累計給油卻沒動的時間（s）
        self.t_prev: float | None = None
        self.moving_since: float | None = None
        self.push_t = -1e9  # 最後一次「給油但車速 ≈ 0」
        self.attempts: list[float] = []
        self.rev_steer = 0.0
        self.level = 0  # 這一次是 window_s 內的第幾次重試（0 = 第一次）
        self.last_sign = 0.0  # 上一次倒車的方向盤方向
        self.rev_s = self.cfg.reverse_s
        self.fwd_s = self.cfg.forward_s
        self.fwd_steer = self.cfg.forward_steer
        self.count = 0  # 累計脫困次數（給 HUD / 記錄）
        self.turnarounds = 0  # 主動掉頭次數
        self.side = 1.0  # 路徑筆直時的繞行側：+1 = 倒車往右打（車頭往左），每次交替
        self.look_t = -1e9  # 開始按住 R3（往後看）的時間
        self.kturn = False  # 這次是主動掉頭（倒車、往前都打滿）
        self.rear_aborts = 0  # 後方有障礙而沒倒／止退的次數（給呼叫端印訊息）

    @property
    def active(self) -> bool:
        return self.phase != "idle"

    def _rising(self, t: float, v_est: float | None) -> bool:
        """比 stuck_rising_s 秒前（那 0.5 s 裡最慢的時候）快了 stuck_rising_dv 以上（還在加速）。
        取最小值：起步瞬間光流常量到一小段倒退（2026-11-21 第六十七輪 −0.7 m/s），|v| 在那一刻是高的。"""
        c = self.cfg
        if v_est is None:
            return False
        old = [v for tt, v in self.v_hist if t - tt >= c.stuck_rising_s]
        return bool(old) and v_est - min(old) >= c.stuck_rising_dv

    def _rear(self, rear: tuple | None, v_est: float | None) -> str:
        """後方狀態："clear" / "blocked" / "unknown"（還沒有轉頭之後的偵測）/ "off"（沒有後方感知）。
        rear = (偵測時間, 車尾到最近障礙物的距離 m（沒有 = inf）[, 鏡頭確認朝後的時間（None = 還沒）])。"""
        c = self.cfg
        if rear is None or not (c.rear_check and c.look_back):
            return "off"
        t_obs, gap = rear[0], rear[1]
        t_back = rear[2] if len(rear) > 2 else None
        settled = (t_back is not None and t_back >= self.look_t and t_obs > t_back) or t_obs >= self.look_t + c.look_settle_s
        if not settled:
            return "unknown"  # 還是轉頭前的畫面（看到的是前面那個障礙物）
        return "blocked" if gap < max(c.rear_gap_m, (v_est or 0.0) * c.rear_ttc_s) else "clear"

    def update(self, t: float, *, engaged: bool, throttle_cmd: float, v_est: float | None,
               k_target: float, rear: tuple[float, float] | None = None,
               side_hint: float | None = None) -> RecoveryOutput | None:
        """每個控制 tick 呼叫。回傳 None = 一般控制；否則照回傳值輸出（覆蓋一般控制）。
        rear：往後看的畫面裡、倒車路徑上最近的障礙物（偵測時間, 距離 m）；None = 沒有後方感知（照舊盲倒）。
        side_hint：擋住車子的東西在哪一邊、應該往哪邊繞（> 0 = 往左繞，跟 k_target 同號；None = 不知道）。
        路徑筆直時第一次嘗試用它，取代左右交替的盲猜。"""
        c = self.cfg
        look = BTN_R3 if c.look_back else 0
        if not c.enabled or not engaged:
            self.phase, self.stuck_since = "idle", None
            return None
        if self.phase == "idle":
            if v_est is not None:
                self.v_hist = [h for h in self.v_hist if t - h[0] < c.stuck_rising_s + 0.5] + [(t, v_est)]
            slow = v_est is None or v_est < c.stuck_speed_mps
            pushing = throttle_cmd >= c.stuck_throttle and slow
            dt = 0.0 if self.t_prev is None else min(0.2, max(0.0, t - self.t_prev))
            self.t_prev = t
            rising = self._rising(t, v_est)
            if slow:
                self.moving_since = None
            else:
                self.moving_since = self.moving_since if self.moving_since is not None else t
                if t - self.moving_since >= c.stuck_moving_s:
                    self.push_accum = 0.0
            if pushing and not rising:
                self.push_accum += dt
            if pushing:
                self.push_t = t
            # 給油推不動；油門短暫放開（< stuck_gap_s）但車還是沒動 → 繼續算
            if slow and (pushing or (self.stuck_since is not None and t - self.push_t < c.stuck_gap_s)):
                if self.stuck_since is None:
                    self.stuck_since = t
                if pushing and ((t - self.stuck_since >= c.stuck_time_s
                                 and (not rising or t - self.stuck_since >= c.stuck_max_s))
                                or self.push_accum >= c.stuck_accum_s):
                    self.stuck_since = None
                    self.push_accum = 0.0
                    self.attempts = [a for a in self.attempts if t - a < c.window_s] + [t]
                    if len(self.attempts) > c.max_attempts:
                        self.attempts = []
                        return RecoveryOutput("give_up", brake=c.stop_brake, give_up=True)
                    self.count += 1
                    self.kturn = False
                    lv = self.level = min(len(self.attempts) - 1, len(c.escalate) - 1)
                    mr, ms, mf, mfs = c.escalate[lv]
                    # 倒車方向：路徑在左（k > 0）→ 往右打，倒車讓車頭往左轉；路徑幾乎筆直 → 每一起卡住左右交替。
                    # 同一起卡住的重試：第二次同一側、加大；第三次以後換邊
                    if lv == 0 or self.last_sign == 0.0:
                        if abs(k_target) < c.reverse_steer_min_k and side_hint:
                            # 看得到擋住的東西（違停的車、人）：往另一邊繞。離線模擬（tools/recovery_sim.py）：
                            # 盲猜猜錯邊時要多試 1–2 次
                            sign = math.copysign(1.0, side_hint)
                        elif abs(k_target) < c.reverse_steer_min_k:
                            sign = self.side
                            self.side = -self.side
                        else:
                            sign = math.copysign(1.0, k_target)
                    elif lv == 1:
                        sign = self.last_sign
                    else:
                        sign = -self.last_sign
                    self.last_sign = sign
                    self.rev_steer = sign * min(0.95, c.reverse_steer * ms)
                    self.rev_s = c.reverse_s * mr
                    self.fwd_s = c.forward_s * mf
                    self.fwd_steer = min(0.95, c.forward_steer * mfs)
                    self._enter("stop", t)
            else:
                self.stuck_since = None
            if self.phase == "idle":
                return None
        el = t - self.t_phase
        if self.phase == "stop":
            rs = self._rear(rear, v_est)
            # 還在往前滑才踩 L2 煞；已經停住時踩 L2 = 倒車（還沒看後面就倒了）→ 只按 R3 轉頭
            moving = v_est is None or v_est > c.still_v
            if el < c.stop_s:
                return RecoveryOutput("stop", brake=c.stop_brake if moving else 0.0, buttons=look)
            if rs == "unknown" and el < c.stop_s + c.rear_obs_wait_s:
                return RecoveryOutput("stop", buttons=look)  # 等轉頭之後的偵測
            if rs == "blocked":
                self.rear_aborts += 1
                self._enter("rear_wait", t)
            else:
                self._enter("reverse", t)
        if self.phase == "rear_wait":
            # 停著（不踩 L2：停住踩 L2 = 倒車）、繼續往後看，等後面的人／車離開
            rs = self._rear(rear, v_est)
            if rs != "blocked":
                self._enter("reverse", t)
            elif t - self.t_phase >= c.rear_wait_s:
                self._enter("idle", t)
                return None
            else:
                return RecoveryOutput("rear_wait", buttons=look)
        if self.phase == "reverse":
            el_r = t - self.t_phase
            blocked = el_r >= c.reverse_blocked_s and v_est is not None and abs(v_est) < 0.3
            if self._rear(rear, v_est) == "blocked":
                self.rear_aborts += 1
                self._enter("rear_stop", t)
            elif el_r >= self.rev_s or blocked:
                self._enter("coast", t)
            else:
                return RecoveryOutput("reverse", steer=self.rev_steer, brake=c.reverse_l2, buttons=look)
        if self.phase == "rear_stop":
            # 倒車中後面冒出人／車：踩一下 R2 止退（倒退中 R2 = 煞車），再照常滑停 → 往前
            if t - self.t_phase >= c.rear_stop_s:
                self._enter("coast", t)
            else:
                return RecoveryOutput("rear_stop", throttle=c.rear_stop_r2, buttons=look)
        if self.phase == "coast":
            el_c = t - self.t_phase
            if el_c >= c.coast_s:
                self._enter("forward", t)
            else:
                tap = c.look_back and c.cam_reset_gap_s <= el_c < c.cam_reset_gap_s + c.cam_reset_s
                return RecoveryOutput("coast", buttons=BTN_R3 if tap else 0)
        if self.phase == "forward":
            if t - self.t_phase >= (c.turnaround_forward_s if self.kturn else self.fwd_s):
                self._enter("idle", t)
                return None
            # 倒車時往右打（車頭轉向左）→ 往前時往左打，繼續從障礙物左邊繞過去
            f_steer = c.turnaround_steer if self.kturn else self.fwd_steer
            fwd_steer = 0.0 if self.rev_steer == 0.0 else -math.copysign(f_steer, self.rev_steer)
            return RecoveryOutput("forward", steer=fwd_steer,
                                  throttle=c.turnaround_forward_r2 if self.kturn else c.forward_r2)
        return None

    def trigger_turnaround(self, t: float, k_target: float) -> bool:
        """主動倒車掉頭（路線在車後方時）：跟脫困同一套流程（煞停 → 按住 R3 倒車、方向盤反打 → 往前），
        但不算「卡住」，不計入放棄次數。k_target > 0 = 路線在左（倒車往右打 → 車頭往左轉）。"""
        if self.phase != "idle" or not self.cfg.enabled:
            return False
        c = self.cfg
        self.rev_steer = math.copysign(c.turnaround_steer, k_target if k_target != 0 else self.side)
        self.rev_s, self.level = c.reverse_s, 0
        self.kturn = True
        self.turnarounds += 1
        self._enter("stop", t)
        return True

    def _enter(self, phase: str, t: float) -> None:
        if phase == "stop":
            self.look_t = t  # 煞停階段就按住 R3
            self.v_hist = []
            self.push_accum = 0.0
        if phase == "idle":
            self.t_prev = None
        self.phase, self.t_phase = phase, t
