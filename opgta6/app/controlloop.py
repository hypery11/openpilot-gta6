"""60 Hz 控制執行緒：讀最新 Plan 與 bridge 遙測 → 狀態機 → 橫向／縱向控制 → 送指令。"""

from __future__ import annotations

import math
import threading
import traceback
import time
from dataclasses import dataclass, field

import numpy as np

from ..control.lateral import LateralController, path_curvature_at
from ..control.longitudinal import LongitudinalController
from ..control.mixer import command_flags, make_pad
from ..control.recovery import StuckRecovery
from ..control.state import Engagement, EngagementOutput, State
from ..ipc.udp import CommandSender, TelemetryReceiver
from ..protocol import BTN_R3, Pad, stick_from_float, trigger_from_float
from ..types import Plan
from .config import AppConfig


@dataclass
class ControlStatus:
    """給 UI 與記錄用的控制狀態快照。"""

    t: float = 0.0
    state: State = State.DISABLED
    steer: float = 0.0
    throttle: float = 0.0
    brake: float = 0.0
    v_est: float | None = None
    v_target: float = 0.0
    limiter: str = ""
    lat_mode: str = "none"
    k_target: float = 0.0
    k_cmd: float = 0.0
    frame_age_ms: float = float("inf")
    telem_age_ms: float = float("inf")
    bridge_session: bool = False
    override: bool = False
    estop: bool = False
    alerts: list[str] = field(default_factory=list)
    loop_late_ms: float = 0.0
    lon_state: str = ""


def curvature_ahead(plan: Plan, v: float, horizon_s: float = 4.0) -> float | None:
    """前方 horizon 內最大的路徑曲率（給彎道限速用）。"""
    best = None
    if plan.path_xy is not None and len(plan.path_xy) >= 3:
        dist = max(15.0, v * horizon_s)
        ks = [abs(path_curvature_at(plan.path_xy, s)) for s in np.linspace(5.0, dist, 8)]
        best = max(ks)
    extra = plan.debug.get("curvature_ahead")
    if extra is not None:
        best = max(best or 0.0, abs(extra))
    return best


class ControlLoop(threading.Thread):
    def __init__(self, cfg: AppConfig, sender: CommandSender, telem: TelemetryReceiver, logger=None) -> None:
        super().__init__(name="control", daemon=True)
        self.cfg = cfg
        self.sender = sender
        self.telem = telem
        self.lat = LateralController(cfg.lateral)
        self.lon = LongitudinalController(cfg.longitudinal)
        self.eng = Engagement(cfg.safety)
        self.logger = logger
        self._plan: Plan | None = None
        self._lock = threading.Lock()
        self._stop_evt = threading.Event()
        self._estop_until = 0.0
        self._wake_until = 0.0
        self.recovery = StuckRecovery(cfg.recovery)
        self._wake_t0 = 0.0
        self._cam_t0 = -1e9  # 鏡頭重置（R3）開始時間
        self._cam_last = -1e9
        self._cam_warned = False
        self._cam_auto_count = 0
        self._prev_state = State.DISABLED  # 用來偵測「剛啟用」
        self.status = ControlStatus()
        self.use_model_curvature = False  # openpilot 通過影子模式檢查後才設 True

    # ---- 由其他執行緒呼叫 ----
    def set_plan(self, plan: Plan) -> None:
        with self._lock:
            self._plan = plan

    def toggle_engage(self) -> None:
        self.eng.toggle()

    def estop(self, seconds: float = 1.0) -> None:
        self._estop_until = time.monotonic() + seconds
        self.eng.request_disengage("emergency stop")

    def wake(self, seconds: float = 0.25) -> None:
        """把遊戲從閒置電影視角叫回來：送很小的左搖桿左右擺動（車上 = 前輪擺一下、步行 = 挪半步）。
        不用 R3：還不知道玩家在不在車上；鏡頭重置（R3）等啟用後才做。"""
        self._wake_t0 = time.monotonic()
        self._wake_until = self._wake_t0 + seconds

    def reset_camera(self, force: bool = False, now: float | None = None) -> bool:
        """按住 R3 一下再放開 → 追尾鏡頭回到車正後方。有最短間隔（force 可略過）。"""
        now = time.monotonic() if now is None else now
        if not self.cfg.camera_reset_r3:
            return False
        if not force and now - self._cam_last < self.cfg.camera_reset_min_interval_s:
            return False
        if now - self._cam_t0 < self.cfg.camera_reset_hold_s + self.cfg.camera_reset_settle_s:
            return False  # 正在重置
        self._cam_t0 = self._cam_last = now
        return True

    def camera_phase(self, now: float) -> str | None:
        el = now - self._cam_t0
        if el < self.cfg.camera_reset_hold_s:
            return "press"
        if el < self.cfg.camera_reset_hold_s + self.cfg.camera_reset_settle_s:
            return "settle"
        return None

    def stop(self) -> None:
        self._stop_evt.set()

    # ---- 執行緒本體 ----
    def run(self) -> None:
        dt = 1.0 / self.cfg.control_rate_hz
        next_t = time.monotonic()
        n_err = 0
        while not self._stop_evt.is_set():
            now = time.monotonic()
            late = now - next_t
            try:
                self._tick(now, dt, late)
            except Exception:  # noqa: BLE001
                # 控制執行緒絕不能無聲停掉：記錄錯誤、解除、送放開（不帶 AUTOPILOT → bridge 放行人類或中立）
                n_err += 1
                if n_err <= 3:
                    traceback.print_exc()
                self.eng.request_disengage("control error")
                self.status.alerts = ["Control error: disengaged (see log)"]
                self.sender.send(Pad(), 0)
            next_t += dt
            if next_t < now - 0.1:  # 落後太多就重新對齊，不追趕
                next_t = now + dt
            sleep = next_t - time.monotonic()
            if sleep > 0:
                time.sleep(sleep)
        # 結束時送中立值（不帶 AUTOPILOT 旗標，bridge 會放行人類或中立）
        for _ in range(3):
            self.sender.send(Pad(), 0)

    def _tick(self, now: float, dt: float, late: float) -> None:
        cfg = self.cfg
        with self._lock:
            plan = self._plan
        telem, _ = self.telem.latest()
        telem_age = self.telem.age_s()
        frame_age = now - plan.t_capture_ns / 1e9 if plan is not None else float("inf")
        on_foot = bool(plan is not None and plan.debug.get("on_foot"))
        if on_foot and self.eng.state != State.DISABLED:
            self.eng.request_disengage("player not in a vehicle")
            self.recovery.reset()
            self._cam_t0 = -1e9
        # 脫困、鏡頭重置進行中：鏡頭朝後或還在轉，小地圖／openpilot 暫時看不懂 → 不因感知無效而軟性解除
        cam_phase = self.camera_phase(now)
        rec_active = self.recovery.active or cam_phase is not None
        eo: EngagementOutput = self.eng.update(
            now,
            frame_age_s=frame_age,
            plan_valid=True if rec_active else bool(plan and plan.valid),
            plan_confidence=1.0 if rec_active else (plan.confidence if plan else 0.0),
            telem=telem,
            telem_age_s=telem_age,
        )
        st = self.status
        steer = thr = brk = 0.0
        estop = now < self._estop_until
        v_est = plan.v_est if plan is not None else None
        if (eo.lat_active or eo.long_active) and plan is not None and not estop:
            v = v_est if v_est is not None else cfg.v_assumed
            k_t, mode = self.lat.target_curvature(
                v,
                curvature=plan.curvature if self.use_model_curvature else None,
                path_xy=plan.path_xy,
                lane=plan.debug.get("lane_tuple"),
                heading_err=plan.heading_err_rad,
                t_now_s=now,
                t_capture_s=plan.t_capture_ns / 1e9,
            )
            steer = self.lat.update(v, dt, k_t, t_now_s=now)
            v_t, why = self.lon.target_speed(
                curvature_ahead=curvature_ahead(plan, v),
                lead_ttc_s=plan.lead_ttc_s,
                lead_dist_m=plan.lead_dist_m,
                v_est=v_est,
                perception_limit=plan.target_speed,
                stop_request=plan.stop_request,
            )
            thr, brk = self.lon.update(
                dt, v_est, v_t,
                emergency=plan.emergency_brake,
                hold_brake=cfg.safety.soft_decel if eo.soft_brake else None,
            )
            if eo.lift_throttle:
                thr = 0.0
            if eo.soft_brake:
                steer = self.lat.u_prev  # 軟性解除時維持方向，不再追新路徑
            pad = make_pad(steer, thr, brk)
            flags = command_flags(True)
            st.lat_mode, st.k_target, st.k_cmd = mode, k_t, self.lat.debug.k_cmd
            st.v_target, st.limiter = v_t, why
        else:
            self.lat.reset()
            self.lon.reset()
            pad = Pad()
            flags = command_flags(False, estop=estop)
            if now < self._wake_until and not estop:
                half = (self._wake_until - self._wake_t0) / 2
                pad = Pad(lx=stick_from_float(0.35 if now - self._wake_t0 < half else -0.35))
                flags = command_flags(True)
            st.lat_mode, st.k_target, st.k_cmd = "none", 0.0, 0.0
        # 鏡頭重置的自動觸發（只在開放 R3 時）：剛啟用、或低速時小地圖說鏡頭沒對正／感知失效
        from ..control.state import State as _State

        if cfg.camera_reset_r3 and not estop and not on_foot:
            engaged_any = eo.state in (_State.ENABLED, _State.SOFT_DISABLING)
            slow = v_est is None or v_est < cfg.camera_reset_max_speed
            if engaged_any and self._prev_state == _State.DISABLED:
                self.reset_camera(force=True, now=now)
            elif engaged_any and slow and plan is not None and (plan.debug.get("mm_misaligned") or not plan.valid):
                # 擺正鏡頭後還是一樣（路線真的在旁邊、或根本沒有路線）→ 不要一直按：最多連續 2 次
                if self._cam_auto_count < 2 and self.reset_camera(now=now):
                    self._cam_auto_count += 1
            elif v_est is not None and v_est > 2.0:
                self._cam_auto_count = 0  # 真的開起來了才清零（按住 R3 時鏡頭朝後，感知可能短暫「有效」，不能拿來清零）
            cam_phase = self.camera_phase(now)
        self._prev_state = eo.state
        # 卡住脫困（覆蓋一般控制）

        engaged_now = eo.state == _State.ENABLED and not estop
        k_last = st.k_target if engaged_now else 0.0
        # 路線在車後方（轉向／接近模式的方位角 > 120°）而且幾乎停著 → 直接倒車掉頭（不要往前撞）
        mdeg = plan.debug.get("maneuver_deg") if plan is not None else None
        if (engaged_now and mdeg is not None and abs(mdeg) > cfg.perception.turnaround_min_deg and (v_est is None or v_est < 1.0)
                and cam_phase is None and not self.recovery.active):
            if self.recovery.trigger_turnaround(now, k_target=math.copysign(0.05, mdeg)):
                eo.alerts.append(f"Route behind: turning around ({mdeg:+.0f} deg)")
        # 卡住判定用「最快」的車速估計：光流在暗處常回報 0（其實在動），openpilot 位姿至少還看得出有沒有在動
        v_moving = [x for x in (v_est, (plan.debug.get("v_op") if plan is not None else None)) if x is not None]
        v_check = max(v_moving) if v_moving else None
        rec = self.recovery.update(now, engaged=engaged_now, throttle_cmd=thr, v_est=v_check, k_target=k_last)
        if rec is not None:
            self.lat.reset()
            self.lon.reset()
            if rec.give_up:
                self.eng.request_disengage("stuck: recovery failed repeatedly")
                pad = Pad(l2=trigger_from_float(rec.brake))
            else:
                pad = Pad(buttons=rec.buttons, lx=stick_from_float(rec.steer),
                          l2=trigger_from_float(rec.brake), r2=trigger_from_float(rec.throttle))
            flags = command_flags(True)
            steer, thr, brk = rec.steer, rec.throttle, rec.brake
            st.lat_mode = f"recover:{rec.phase}"
            eo.alerts.append(f"Stuck: recovering ({rec.phase}, attempt {self.recovery.count}, level {self.recovery.level})")
        # 鏡頭重置（覆蓋一般控制，脫困時由脫困流程自己處理 R3）：按住 R3 → 放開等鏡頭轉回；期間維持方向盤、不給油
        if cam_phase is not None and not self.recovery.active and not estop:
            hold_steer = self.lat.u_prev if eo.state != _State.DISABLED else 0.0
            pad = Pad(buttons=BTN_R3 if cam_phase == "press" else 0, lx=stick_from_float(hold_steer))
            flags = command_flags(True)
            steer, thr, brk = hold_steer, 0.0, 0.0
            st.lat_mode = f"camreset:{cam_phase}"
            if cam_phase == "press" and telem is not None and not (telem.output.buttons & BTN_R3) and not self._cam_warned \
                    and now - self._cam_t0 > 0.15 and telem.ap_output:
                self._cam_warned = True
                print("[camera] R3 was not delivered to the PS5: start rpbridge with --allow-buttons 0x800 to enable camera reset", flush=True)
        if estop:
            flags = command_flags(False, estop=True)
            pad = Pad()
        if on_foot:
            eo.alerts.append("Not in a vehicle: get in a car to engage")
        seq = self.sender.send(pad, flags)
        # 狀態快照
        st.t = now
        st.state = eo.state
        st.steer, st.throttle, st.brake = steer, thr, brk
        st.v_est = v_est
        st.frame_age_ms = frame_age * 1e3
        st.telem_age_ms = telem_age * 1e3
        st.bridge_session = bool(telem and telem.session)
        st.override = bool(telem and telem.override)
        st.estop = estop
        st.alerts = eo.alerts
        st.loop_late_ms = late * 1e3
        st.lon_state = self.lon.debug.state
        if self.logger is not None:
            self.logger.log_control(now, seq, st, pad, flags, telem)


def fmt_kmh(v: float | None) -> str:
    return "--" if v is None or not math.isfinite(v) else f"{v * 3.6:.0f}"
