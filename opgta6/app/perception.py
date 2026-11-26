"""感知整合層：依設定載入各感知模組，每張影格跑一次，融合成給控制器的 Plan。

橫向來源優先順序（lateral_source = "auto"）：
  1. openpilot（非影子模式且信心足夠）→ 路徑
  2. 車道線（信心足夠）→ 車道中心二次路徑
  3. 小地圖 GPS 路線 → 航向誤差（或路線折線）
縱向：車速來自 openpilot 位姿或光流；前車／緊急煞車來自 YOLO＋LeadTracker；
小地圖前方轉彎會降低建議車速。
模組載入失敗（缺模型檔等）只會停用該模組，不影響其它模組。
"""

from __future__ import annotations

import math
import time
import traceback
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from ..plan import Plan
from ..types import Frame
from .config import AppConfig, resolve


def offset_path(path: np.ndarray, d: float) -> np.ndarray:
    """沿路徑的左法線平移 d 公尺（左正）。彎道裡不能只改 y，要沿法線方向平移。"""
    p = np.asarray(path, dtype=float)
    if abs(d) < 1e-6 or len(p) < 2:
        return p.copy()
    t = np.gradient(p, axis=0)
    n = np.linalg.norm(t, axis=1, keepdims=True)
    t = t / np.maximum(n, 1e-9)
    return p + d * np.stack([-t[:, 1], t[:, 0]], axis=1)


def _get(obj: Any, *names: str, default: Any = None) -> Any:
    """依序嘗試屬性名稱（各模組的結果 dataclass 欄位名稱略有不同）。"""
    if obj is None:
        return default
    for n in names:
        if isinstance(obj, dict) and n in obj:
            return obj[n]
        if hasattr(obj, n):
            v = getattr(obj, n)
            if v is not None:
                return v
    return default


@dataclass
class ModuleState:
    name: str
    enabled: bool
    instance: Any = None
    error: str = ""
    last_ms: float = 0.0
    result: Any = None
    calls: int = 0
    timings: list[float] = field(default_factory=list)


class PerceptionPipeline:
    def __init__(self, cfg: AppConfig) -> None:
        self.cfg = cfg
        pc = cfg.perception
        self.mods: dict[str, ModuleState] = {
            n: ModuleState(n, en)
            for n, en in (
                ("minimap", pc.minimap),
                ("lanes", pc.lanes),
                ("detector", pc.detector),
                ("flow", pc.flow),
                ("openpilot", pc.openpilot),
            )
        }
        self._shape: tuple[int, int] | None = None
        self.cam = None  # CameraModel（第一張影格時依解析度建立）
        self.v_est: float | None = None
        self.yaw_rate: float | None = None
        self.op_agree_s = 0.0  # openpilot 與其它來源連續一致的時間（影子模式評估用）
        self.route_offset = cfg.perception.route_offset_m  # 小地圖路線 → 車道中心的橫向偏移（線上學習）
        self.route_offset_n = 0
        self.on_lanes = False  # 橫向來源遲滯狀態
        self.on_openpilot = False  # openpilot 車道線遲滯狀態
        self._ctl_status = None
        from collections import deque

        self._v_hist: deque = deque(maxlen=max(1, cfg.perception.speed_median_n))
        self._v_filt: float | None = None
        self._v_t: float | None = None
        self._launch_t0: float | None = None  # 起步模式（鏡頭沒對正）開始時間
        self._hold_t0: float | None = None  # 大路模式直走（看不到車道線）開始時間
        self._hold_m = 0.0  # 直走累計距離
        self._hold_tl = 0.0
        self._maneuver_side = 0.0  # 轉向／接近時決定的那一側（+1 左、-1 右）
        self._foot_n = 0  # 連續幾張判定「玩家步行（不在車上）」
        self._car_n = 0

    # ------------------------------------------------------------ 初始化
    def _init_modules(self, width: int, height: int) -> None:
        pc = self.cfg.perception
        try:
            from ..vision.camera_model import CameraModel

            self.cam = CameraModel(
                width=width, height=height, hfov_deg=pc.cam_hfov_deg, cam_height_m=pc.cam_height_m,
                pitch_deg=pc.cam_pitch_deg, x_m=pc.cam_x_m,
            )
        except Exception as e:  # noqa: BLE001
            self.cam = None
            print(f"[perception] CameraModel 無法建立：{e}")
        builders = {
            "minimap": self._build_minimap,
            "lanes": self._build_lanes,
            "detector": self._build_detector,
            "flow": self._build_flow,
            "openpilot": self._build_openpilot,
        }
        for name, m in self.mods.items():
            if not m.enabled:
                continue
            try:
                m.instance = builders[name]()
            except Exception as e:  # noqa: BLE001
                m.instance = None
                m.error = f"{type(e).__name__}: {e}"

    def _build_minimap(self):
        from ..vision.minimap import MinimapConfig, MinimapRoute

        p = resolve(self.cfg.perception.minimap_config)
        cfg = MinimapConfig.load(p) if p.exists() and hasattr(MinimapConfig, "load") else MinimapConfig()
        return MinimapRoute(cfg)

    def _build_lanes(self):
        from ..vision.lanes import LaneDetector

        try:
            return LaneDetector(cam=self.cam)
        except TypeError:
            return LaneDetector(self.cam)

    def _build_detector(self):
        from ..vision.detector import LeadTracker, ObjectDetector

        p = resolve(self.cfg.perception.detector_model)
        if not p.exists():
            cands = sorted(resolve("models/yolo").glob("*.mlpackage"))
            if not cands:
                raise FileNotFoundError(f"找不到 YOLO Core ML 模型（{p}）；請跑 tools/export_yolo_coreml.py")
            p = cands[0]
        det = ObjectDetector(str(p))
        from ..vision.detector import LeadTrackerConfig

        pc = self.cfg.perception
        tcfg = LeadTrackerConfig(ego_front_m=pc.ego_front_m)
        if pc.ego_box_norm:
            tcfg.ego_box_norm = tuple(float(x) for x in pc.ego_box_norm)
        trk = LeadTracker(cfg=tcfg, cam=self.cam)
        return (det, trk)

    def _build_flow(self):
        from ..vision.flow import FlowSpeedEstimator

        try:
            return FlowSpeedEstimator(cam=self.cam)
        except TypeError:
            return FlowSpeedEstimator(self.cam)

    def _build_openpilot(self):
        from ..models.openpilot import OpenpilotDriver, make_camera

        pc = self.cfg.perception
        p = resolve(pc.openpilot_model)
        if not p.exists():
            raise FileNotFoundError(f"找不到 openpilot 模型（{p}）；請跑 tools/fetch_openpilot_model.py")
        w, h = self._shape[1], self._shape[0]
        cam = make_camera(width=w, height=h, hfov_deg=pc.cam_hfov_deg, height_m=pc.cam_height_m,
                          pitch_deg=pc.cam_pitch_deg)
        # 模型的 expected-delay 輸入：實測迴路延遲（訓練範圍約 0.15–0.65 s）
        lat = min(0.65, max(0.15, self.cfg.lateral.theta_loop_s))
        vh = None
        if pc.openpilot_virtual_hood:
            from ..models.op_geometry import VirtualHood

            vh = VirtualHood(src_x_m=pc.cam_x_m, virt_x_m=pc.openpilot_virt_x_m)
        return OpenpilotDriver(str(p), cam, backend=pc.openpilot_backend, latency_s=lat, vhood=vh)

    def status_lines(self) -> list[str]:
        out = []
        for m in self.mods.values():
            if not m.enabled:
                out.append(f"{m.name}: 停用（設定）")
            elif self._shape is None:
                out.append(f"{m.name}: 等第一張影格才載入")
            elif m.instance is None:
                out.append(f"{m.name}: 載入失敗 — {m.error}")
            else:
                out.append(f"{m.name}: OK")
        return out

    # ------------------------------------------------------------ 每張影格
    def _run(self, name: str, fn) -> Any:
        m = self.mods[name]
        if m.instance is None:
            m.result = None
            return None
        t0 = time.perf_counter()
        try:
            m.result = fn(m.instance)
        except Exception as e:  # noqa: BLE001
            m.result = None
            if m.calls < 3:
                print(f"[perception] {name} 錯誤：{e}")
                traceback.print_exc()
        m.last_ms = (time.perf_counter() - t0) * 1e3
        m.calls += 1
        return m.result

    def process(self, frame: Frame, ctl_status=None) -> Plan:
        self._ctl_status = ctl_status
        h, w = frame.height, frame.width
        if self._shape != (h, w):
            first = self._shape is None
            self._shape = (h, w)
            self._init_modules(w, h)
            if first:
                for s in self.status_lines():
                    print(f"[perception] {s}")
        bgr = frame.bgr()
        t_s = frame.t_capture_ns / 1e9
        mm = self._run("minimap", lambda m: m.process(bgr))
        det_res = self._run("detector", lambda dt: dt[0].process(bgr, frame.t_capture_ns))
        boxes = [d.xyxy for d in det_res.detections] if det_res is not None else None  # 車道線遮掉車輛
        ln = self._run("lanes", lambda m: m.process(bgr, boxes=boxes))
        fl = self._run("flow", lambda m: m.process(frame))
        op = self._run("openpilot", lambda m: m.step(frame, v_ego=self.v_est, t_ns=frame.t_capture_ns))
        dets_lead = None
        if det_res is not None:
            # 前車走廊沿著預測路徑彎（車道線優先，其次小地圖路線）
            path, curv = self._corridor(ln, mm)
            lead = None
            try:
                lead = self.mods["detector"].instance[1].update(
                    det_res, t_s=t_s, frame_wh=(w, h), path_xy=path, curvature=curv)
            except Exception as e:  # noqa: BLE001
                if self.mods["detector"].calls < 3:
                    print(f"[perception] LeadTracker 錯誤：{e}")
            dets_lead = (det_res, lead)
            self.mods["detector"].result = dets_lead
        return self._fuse(frame, mm, ln, fl, dets_lead, op)

    @staticmethod
    def _corridor(ln, mm):
        from ..control.lateral import lane_to_path

        if ln is not None and float(_get(ln, "confidence", default=0.0)) >= 0.4:
            off = _get(ln, "lateral_offset_m")
            if off is not None:
                hd = float(_get(ln, "heading_rad", default=0.0))
                cv = float(_get(ln, "curvature", default=0.0))
                return lane_to_path(float(off), hd, cv), cv
        if mm is not None and _get(mm, "found", default=False):
            route = _get(mm, "route_xy")
            if route is not None and len(route) >= 3:
                return np.asarray(route, float), _get(mm, "curvature_ahead")
        return None, None

    # ------------------------------------------------------------ 融合
    def _fuse(self, frame: Frame, mm, ln, fl, dets_lead, op) -> Plan:
        pc = self.cfg.perception
        plan = Plan(t_capture_ns=frame.t_capture_ns)
        # 車速：openpilot 位姿優先（影子模式也可用），其次光流
        v_op = None
        op_valid = op is not None and bool(getattr(op, "valid", False))
        if op_valid:
            v_op = float(op.pose_v[0])
        v_fl = _get(fl, "v_mps", "speed_mps", "v_est", "speed")
        fl_ok = v_fl is not None and bool(_get(fl, "valid", "ok", default=True))
        op_ok = v_op is not None and math.isfinite(v_op)
        if pc.speed_source == "openpilot":
            v = v_op if op_ok else (float(v_fl) if fl_ok else None)
        else:  # auto / flow：光流優先（在模擬器真值上誤差中位數約 2%），失效時才用 openpilot
            v = float(v_fl) if fl_ok else (v_op if op_ok and pc.speed_source == "auto" else None)
        if v is not None:
            # 車速濾波：暗處光流偶爾冒出離譜值（例如實際 14 m/s 卻量到 28）→ 直接用會害縱向控制猛踩煞車。
            # 先取最近幾次的中位數去掉單發離群值，再限制變化率（物理上車速不會瞬間跳）
            v = max(0.0, v * pc.speed_scale)
            self._v_hist.append(v)
            vm = float(np.median(self._v_hist))
            t_now = frame.t_capture_ns / 1e9
            if self._v_filt is None or self._v_t is None:
                self._v_filt = vm
            else:
                dt = min(0.5, max(1e-3, t_now - self._v_t))
                a = pc.speed_max_accel
                self._v_filt = self._v_filt + float(np.clip(vm - self._v_filt, -a * dt, a * dt))
            self._v_t = t_now
            self.v_est = self._v_filt
            plan.debug["v_raw"] = v
        plan.debug["v_op"] = v_op
        plan.debug["v_flow"] = None if v_fl is None else float(v_fl)
        plan.v_est = self.v_est
        yaw = _get(fl, "yaw_rate", "yaw_rate_rps")
        if op_valid:
            yaw = float(op.pose_w[2])
        plan.debug["yaw_rate"] = yaw

        src = pc.lateral_source
        lat_used = None
        # openpilot：注意它的「信心值」是在預測人會不會接手，平常也常是紅色，不能當閘門；
        # 改用 valid（已暖機、輸出有限）＋自車道兩條線的機率。
        lane_thr = pc.openpilot_lane_off if self.on_openpilot else pc.openpilot_lane_on
        op_lane_ok = op_valid and float(min(op.lane_line_probs[1], op.lane_line_probs[2])) > lane_thr
        self.on_openpilot = op_lane_ok
        if op_valid:
            plan.debug["op_lane_probs"] = [round(float(x), 2) for x in op.lane_line_probs]
            try:
                x_car = pc.openpilot_virt_x_m if pc.openpilot_virtual_hood else pc.cam_x_m
                ll = np.asarray(op.lane_lines)  # (4, 33, 2)：x 前、y 左；原點在（虛擬）鏡頭
                xq = -x_car  # 車身中心在鏡頭座標的 x
                yl = float(np.interp(xq, ll[1, :, 0], ll[1, :, 1]))
                yr = float(np.interp(xq, ll[2, :, 0], ll[2, :, 1]))
                plan.debug["op_center_m"] = round(-(yl + yr) / 2, 3)  # 自車相對自車道中心的偏移，+ = 偏右
                plan.debug["op_lane_width_m"] = round(yl - yr, 2)
            except Exception:  # noqa: BLE001
                pass
        if op_lane_ok and (src == "openpilot" or (src == "auto" and not pc.openpilot_shadow)):
            xy = np.asarray(op.plan_xy, dtype=float).copy()
            # 模型路徑原點在（虛擬）鏡頭正下方 → 換到車身座標（追尾鏡頭在車後 → x 加負值；虛擬車頭鏡頭在車頭附近）
            xy[:, 0] += pc.openpilot_virt_x_m if pc.openpilot_virtual_hood else pc.cam_x_m
            xy = xy[xy[:, 0] > 0.5]
            if len(xy) >= 3:
                plan.path_xy = xy
                plan.curvature = float(op.desired_curvature)
                lat_used = "openpilot"
            else:
                # 停著（或很慢）時 openpilot 的軌跡很短（它預測自己不會動），扣掉鏡頭在車後的位移就沒點了
                # → 用它的期望曲率畫一段弧當路徑（停著時接近 0 = 直直起步；開起來就換回完整軌跡）
                from ..control.lateral import lane_to_path

                plan.path_xy = lane_to_path(0.0, 0.0, float(op.desired_curvature))
                plan.curvature = float(op.desired_curvature)
                plan.debug["op_arc"] = True
                lat_used = "openpilot"
        # 大路模式（只用 openpilot）看不到車道線：維持車頭方向直走（路口直走），限速、限時
        t_now = frame.t_capture_ns / 1e9
        st_ = getattr(self._ctl_status, "state", None)
        engaged_ = st_ is not None and getattr(st_, "value", str(st_)) != "disabled"
        if not engaged_:
            self._hold_t0, self._hold_m = None, 0.0  # 解除時歸零（停著時 openpilot 本來就看不到車道線）
        if lat_used is None and src == "openpilot" and pc.openpilot_hold_fallback and op_valid:
            if self._hold_t0 is None:
                self._hold_t0, self._hold_m, self._hold_tl = t_now, 0.0, t_now
            # 用行駛距離限制「盲直走」（停著不耗額度）；時間只當保險
            self._hold_m += max(0.0, self.v_est or 0.0) * min(0.5, max(0.0, t_now - self._hold_tl))
            self._hold_tl = t_now
            plan.debug["hold_m"] = round(self._hold_m, 1)
            if self._hold_m <= pc.openpilot_hold_max_m and t_now - self._hold_t0 <= pc.openpilot_hold_max_s:
                plan.path_xy = None
                plan.heading_err_rad = 0.0
                plan.target_speed = pc.openpilot_hold_speed if plan.target_speed is None else min(plan.target_speed, pc.openpilot_hold_speed)
                lat_used = "hold"
        elif lat_used == "openpilot":
            self._hold_t0, self._hold_m = None, 0.0
        # 車道線
        ln_conf = float(_get(ln, "confidence", default=0.0))
        # 遲滯：信心 ≥ lanes_on_conf 才切進車道線，< lanes_off_conf 才離開
        self.on_lanes = ln_conf >= (pc.lanes_off_conf if self.on_lanes else pc.lanes_on_conf)
        lane_tuple = None
        off = _get(ln, "lateral_offset_m", "offset_m")
        if ln is not None and off is not None and ln_conf >= pc.lanes_off_conf:
            lane_tuple = (float(off), float(_get(ln, "heading_rad", "heading", default=0.0)),
                          float(_get(ln, "curvature", default=0.0)))
        if lat_used is None and lane_tuple is not None and self.on_lanes and src in ("auto", "lanes"):
            plan.lateral_offset_m = lane_tuple[0]
            plan.debug["lane_tuple"] = lane_tuple
            lat_used = "lanes"
        # 小地圖
        mm_found = bool(_get(mm, "found", default=False))
        if mm_found:
            he = _get(mm, "heading_err_far_rad", "heading_err_rad", "heading_err_near_rad")
            route = _get(mm, "route_xy", "route_m", "polyline_m")
            route = np.asarray(route, dtype=float) if route is not None and len(route) >= 3 else None
            # 兩個來源都可靠時，線上學習「車道中心 − GPS 線」在前方 10 m 的橫向差
            if route is not None and lane_tuple is not None and ln_conf >= pc.lanes_on_conf:
                from ..control.lateral import lane_to_path, path_point_at_arclength

                pl = path_point_at_arclength(lane_to_path(*lane_tuple), 10.0)
                pr = path_point_at_arclength(offset_path(route, self.route_offset), 10.0)
                if pl is not None and pr is not None:
                    resid = float(pl[1] - pr[1])  # 車道中心相對「修正後路線」的差
                    plan.debug["lane_route_resid"] = round(resid, 2)
                    converged = self.route_offset_n >= 60
                    if converged and abs(resid) > 1.6:
                        # 車道線跟 GPS 路線差超過半個車道：多半是車道線鎖到隔壁車道 → 這張不信任車道線
                        if lat_used == "lanes":
                            lat_used = None
                            plan.lateral_offset_m = None
                            plan.debug.pop("lane_tuple", None)
                        plan.debug["lanes_rejected"] = True
                    elif not converged or abs(resid) < 1.0:
                        a = 0.05 if not converged else 0.01
                        self.route_offset = float(np.clip(self.route_offset + a * resid, -4.0, 4.0))
                        self.route_offset_n += 1
            plan.debug["route_offset"] = round(self.route_offset, 2)
            # 鏡頭沒在車後（停車後 GTA 的追尾鏡頭不會自己轉回來；小地圖跟著鏡頭轉）→ 路線一開始就往側面／後面走。
            # 這時不能拿小地圖掌舵：路線前 8 m 的方位角超過門檻就當成不可用（擋住啟用、行駛中觸發軟性解除）
            misaligned = False
            if route is not None:
                d8 = np.hypot(route[:, 0], route[:, 1])
                j = int(np.argmax(d8 >= 8.0)) if d8.max() >= 8.0 else len(route) - 1
                ang = math.degrees(math.atan2(route[j, 1], route[j, 0]))
                plan.debug["mm_start_deg"] = round(ang, 1)
                misaligned = abs(ang) > pc.minimap_max_start_deg
                if misaligned:
                    plan.debug["mm_misaligned"] = True
            if lat_used is None and src in ("auto", "minimap") and not misaligned:
                if route is not None:
                    plan.path_xy = offset_path(route, self.route_offset)
                plan.heading_err_rad = None if he is None else float(he)
                lat_used = "minimap"
            turn = _get(mm, "turn_ahead")
            turn_d = _get(mm, "turn_distance_m", "turn_ahead_dist_m")
            if turn and turn_d is not None and turn_d < 60 and not misaligned:
                plan.target_speed = 8.0 if turn_d < 30 else 11.0  # 前方路口轉彎先減速
            ca = _get(mm, "curvature_ahead", "curvature_preview")
            if ca is not None and not misaligned:
                plan.debug["curvature_ahead"] = float(ca)
        # 路線在側面／後面（鏡頭已由控制迴圈用 R3 擺回車後，所以方向可信）→ 低速朝路線那側轉過去（turn）；
        # 小地圖上有路線但離車子太遠（停車場裡、路邊）→ 朝最近的路線點開過去（approach）。
        # 都限速 turn_speed_mps、最多 turn_max_s 秒（逾時 → 感知無效 → 平緩停車）；撞到東西由脫困流程反打倒車（三點掉頭）。
        maneuver = None
        t_now = frame.t_capture_ns / 1e9
        # 只在起步／極低速時做（行駛中導航要轉彎或迴轉時，不能在車流中突然橫越車道；那是導航版的工作）
        slow_now = self.v_est is None or self.v_est < pc.turn_max_start_speed or self._launch_t0 is not None
        if lat_used is None and src in ("auto", "minimap") and slow_now:
            if mm_found and plan.debug.get("mm_misaligned") and plan.debug.get("mm_start_deg") is not None:
                maneuver = ("turn", math.radians(float(plan.debug["mm_start_deg"])))
            elif mm is not None and not mm_found and _get(mm, "approach_xy") is not None:
                ax, ay = _get(mm, "approach_xy")
                maneuver = ("approach", math.atan2(ay, ax))
                plan.debug["mm_approach_m"] = round(math.hypot(ax, ay), 1)
        if maneuver is not None:
            # 路線幾乎在正後方（> 150°）時 ±180° 會因雜訊左右跳 → 沿用上一次決定的那一側
            name, ang = maneuver
            if abs(math.degrees(ang)) > 150.0 and self._maneuver_side != 0.0:
                ang = math.copysign(abs(ang), self._maneuver_side)
                maneuver = (name, ang)
            else:
                self._maneuver_side = math.copysign(1.0, ang) if ang != 0 else self._maneuver_side
            st = getattr(self._ctl_status, "state", None)
            engaged = st is not None and getattr(st, "value", str(st)) != "disabled"
            if not engaged:
                self._launch_t0 = None  # 允許啟用；啟用後才開始計時
            elif self._launch_t0 is None:
                self._launch_t0 = t_now
            if self._launch_t0 is None or t_now - self._launch_t0 <= pc.turn_max_s:
                name, ang = maneuver
                lim = math.radians(pc.turn_max_heading_deg)
                plan.path_xy = None
                plan.heading_err_rad = float(np.clip(ang, -lim, lim))
                plan.target_speed = min(plan.target_speed if plan.target_speed is not None else 1e9, pc.turn_speed_mps)
                plan.debug["maneuver_deg"] = round(math.degrees(ang), 1)
                lat_used = name
        else:
            self._launch_t0 = None
            self._maneuver_side = 0.0
        # 前車與緊急煞車
        if dets_lead is not None:
            _, lead = dets_lead
            if lead is not None:
                plan.lead_ttc_s = _get(lead, "ttc_s", "ttc")
                plan.lead_dist_m = _get(lead, "dist_m", "distance_m")
                plan.emergency_brake = bool(_get(lead, "emergency_brake", "emergency", default=False))
        # openpilot 掌舵但看不到車道線（夜裡、沒標線）：它的無車道線路徑容易往路肩飄 → 降速
        if lat_used == "openpilot" and pc.openpilot_lowconf_lane > 0 and op_valid:
            lane_min = float(min(op.lane_line_probs[1], op.lane_line_probs[2]))
            if lane_min < pc.openpilot_lowconf_lane:
                cap = pc.openpilot_lowconf_speed
                plan.target_speed = cap if plan.target_speed is None else min(plan.target_speed, cap)
                plan.debug["op_lowconf"] = round(lane_min, 2)
        if pc.openpilot_use_stop and op_valid and bool(op.should_stop) and lat_used == "openpilot":
            plan.stop_request = True
        plan.sources = [lat_used] if lat_used else []
        plan.valid = lat_used is not None
        plan.confidence = {
            "openpilot": float(min(op.lane_line_probs[1], op.lane_line_probs[2])) if op_valid else 0.0,
            "lanes": ln_conf,
            "minimap": float(_get(mm, "confidence", default=0.6)),
            "turn": 0.5,
            "approach": 0.5,
            "hold": 0.5,
        }.get(lat_used, 0.0)
        plan.debug["lat_source"] = lat_used or "none"
        plan.debug["timings_ms"] = {n: round(m.last_ms, 1) for n, m in self.mods.items() if m.instance is not None}
        self._update_shadow(plan, op if op_valid else None)
        # 電影／過場視角（上下黑邊）：不是可以開車的畫面
        if self._letterbox(frame):
            plan.valid = False
            plan.sources = []
            plan.confidence = 0.0
            plan.debug["lat_source"] = "cinematic"
            plan.debug["cinematic"] = True
        # 玩家不在車上（被拖下車、被逮捕後重生、下車走路）：畫面中央自車位置是一個大的人形、而且沒看到自己的車
        elif self._on_foot(dets_lead, frame.width, frame.height):
            plan.valid = False
            plan.sources = []
            plan.confidence = 0.0
            plan.debug["lat_source"] = "on_foot"
            plan.debug["on_foot"] = True
        return plan

    @staticmethod
    def _letterbox(frame) -> bool:
        """上下各 4% 的列是均勻的黑（NV12 limited range 的黑 = 16），中間正常 → 電影視角的黑邊。"""
        try:
            y = frame.gray()
        except Exception:  # noqa: BLE001
            return False
        h = y.shape[0]
        k = max(2, int(0.04 * h))
        top, bot, mid = y[:k], y[-k:], y[h // 3: 2 * h // 3]
        return (float(top.mean()) < 22.0 and float(bot.mean()) < 22.0 and float(top.std()) < 3.0
                and float(bot.std()) < 3.0 and float(mid.mean()) > 30.0)

    def _on_foot(self, dets_lead, w: int, h: int) -> bool:
        if dets_lead is None or w <= 0 or h <= 0:
            return self._foot_n >= 3
        det_res, _lead = dets_lead
        trk = self.mods["detector"].instance[1] if self.mods["detector"].instance is not None else None
        eb = getattr(trk, "ego_box", None)
        if eb is None:
            return False
        ex0, ey0, ex1, ey1 = (float(v) for v in eb)
        person = car = False
        for d in getattr(det_res, "detections", []):
            x0, y0, x1, y1 = (float(v) for v in d.xyxy)
            cx, cy = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
            inside = ex0 <= cx <= ex1 and ey0 <= cy <= ey1
            if d.name == "person" and inside and (y1 - y0) > 0.25 * h and d.conf >= 0.5:
                person = True
            elif d.name in ("car", "truck", "bus") and inside and (x1 - x0) > 0.15 * w:
                car = True
        if person and not car:
            self._foot_n, self._car_n = self._foot_n + 1, 0
        else:
            self._car_n += 1
            if self._car_n >= 5:
                self._foot_n = 0
        return self._foot_n >= 3

    def _update_shadow(self, plan: Plan, op) -> None:
        """openpilot 影子模式評估：與目前掌舵來源的曲率差夠小就累積一致時間。"""
        if op is None or plan.debug.get("lat_source") in (None, "none", "openpilot"):
            return
        k_op = _get(op, "desired_curvature")
        if k_op is None:
            return
        plan.debug["op_curvature"] = float(k_op)

    # ------------------------------------------------------------ 畫面
    def draw(self, img: np.ndarray, plan: Plan) -> np.ndarray:
        for name in ("lanes", "minimap", "detector", "openpilot", "flow"):
            m = self.mods[name]
            if m.instance is None or m.result is None:
                continue
            try:
                if name == "detector":
                    det, trk = m.instance
                    det_res, lead = m.result
                    det.draw(img, det_res)
                    if lead is not None:
                        trk.draw(img, lead)
                elif name == "openpilot":
                    # HUD（ui.draw_hud）左上角佔到 y≈125（720p 基準）→ openpilot 文字面板放在它下面，不要疊在一起
                    m.instance.draw(img, m.result, hud_org=(10.0, 135.0))
                else:
                    m.instance.draw(img, m.result)
            except Exception as e:  # noqa: BLE001
                if m.calls < 3:
                    print(f"[perception] {name}.draw 錯誤：{e}")
        return img

    def draw_on_camera(self, raw_bgr: np.ndarray, plan: Plan, rectifier) -> np.ndarray:
        """鏡頭模式的「擋風玻璃視角」：疊圖畫在黑色圖層，再用反向單應性矩陣投回原始鏡頭畫面。"""
        if self._shape is None:
            return raw_bgr
        H = getattr(rectifier, "homography", None)  # 未畸變鏡頭像素 → 螢幕像素
        if H is None:
            return raw_bgr
        layer = np.zeros((self._shape[0], self._shape[1], 3), np.uint8)
        self.draw(layer, plan)
        import cv2

        sx = self._shape[1] / rectifier.config.out_size[0]
        sy = self._shape[0] / rectifier.config.out_size[1]
        S = np.diag([sx, sy, 1.0])  # 感知畫面與校正輸出尺寸不同時的縮放
        H_inv = np.linalg.inv(S @ np.asarray(H))
        warped = cv2.warpPerspective(layer, H_inv, (raw_bgr.shape[1], raw_bgr.shape[0]), flags=cv2.INTER_NEAREST)
        mask = warped.any(axis=2)
        raw_bgr[mask] = (0.35 * raw_bgr[mask] + 0.65 * warped[mask]).astype(np.uint8)
        return raw_bgr

    def hud_lines(self, plan: Plan) -> list[str]:
        t = plan.debug.get("timings_ms", {})
        return [f"src {plan.debug.get('lat_source', 'none')} ofs={plan.debug.get('route_offset', 0):+.2f}  "
                + " ".join(f"{k[:3]}={v:.0f}" for k, v in t.items())]

    def summary(self, plan: Plan) -> dict:
        return {
            "t_capture_ns": plan.t_capture_ns, "valid": plan.valid, "src": plan.debug.get("lat_source"),
            "curvature": plan.curvature, "heading_err": plan.heading_err_rad, "lat_off": plan.lateral_offset_m,
            "v_est": plan.v_est, "yaw_rate": plan.debug.get("yaw_rate"), "ttc": plan.lead_ttc_s,
            "ebrake": plan.emergency_brake, "op_k": plan.debug.get("op_curvature"),
            "timings_ms": plan.debug.get("timings_ms"),
            # 評估用（tools/drive_report.py）
            "op_lanes": plan.debug.get("op_lane_probs"), "op_center": plan.debug.get("op_center_m"),
            "op_width": plan.debug.get("op_lane_width_m"), "v_raw": plan.debug.get("v_raw"),
            "v_op": plan.debug.get("v_op"), "v_flow": plan.debug.get("v_flow"), "target_speed": plan.target_speed,
            "lead_dist": plan.lead_dist_m, "op_lowconf": plan.debug.get("op_lowconf"), "op_arc": plan.debug.get("op_arc"),
        }
